"""Download the hand-labelled subset of Sen1Floods11 v1.1 from its public GCS bucket.

Idempotent: files already present with a matching MD5 are skipped. Every download is
checksum-verified against the bucket's MD5 before it replaces the destination file.
"""

import base64
import hashlib
import json
import os
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

BUCKET = "sen1floods11"
VERSION_PREFIX = "v1.1/"
VOLUME_SUBDIR = "sen1floods11"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
PUBLIC_BASE = f"https://storage.googleapis.com/{BUCKET}/"

HAND_LABELED_DIR = f"{VERSION_PREFIX}data/flood_events/HandLabeled/"
HAND_LABELED_LAYERS = ("S1Hand", "LabelHand", "S1OtsuLabelHand", "JRCWaterHand")
EXPECTED_CHIP_COUNT = 446

SUBSET_PREFIXES = (
    *(f"{HAND_LABELED_DIR}{layer}/" for layer in HAND_LABELED_LAYERS),
    f"{VERSION_PREFIX}splits/flood_handlabeled/",
    f"{VERSION_PREFIX}catalog/sen1floods11_hand_labeled_source/",
    f"{VERSION_PREFIX}catalog/sen1floods11_hand_labeled_label/",
    f"{VERSION_PREFIX}Sen1Floods11_Metadata.geojson",
)

DOWNLOAD_WORKERS = 8
HTTP_TIMEOUT_S = 60
MD5_READ_CHUNK = 1 << 20


def _http_get_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as response:
        return response.read()


def _http_get_json(url: str) -> dict:
    return json.loads(_http_get_bytes(url))


@dataclass(frozen=True)
class Transport:
    """How bytes and JSON are fetched; tests swap in fakes."""

    fetch_json: Callable[[str], dict] = _http_get_json
    fetch_bytes: Callable[[str], bytes] = _http_get_bytes


HTTP = Transport()


class ChecksumMismatchError(RuntimeError):
    """A downloaded file's MD5 differs from the one the bucket reports."""


class IncompleteDatasetError(RuntimeError):
    """The subset does not contain the expected number of chips per layer."""


@dataclass(frozen=True)
class BucketObject:
    name: str
    size: int
    md5_base64: str


@dataclass(frozen=True)
class SyncReport:
    downloaded: int
    skipped: int


def sync_subset(root: Path, transport: Transport = HTTP) -> SyncReport:
    objects = list_subset(transport)
    validate_chip_counts(objects)
    missing = _missing_objects(objects, root)
    _download_all(missing, root, transport)
    return SyncReport(downloaded=len(missing), skipped=len(objects) - len(missing))


def list_subset(transport: Transport = HTTP) -> list[BucketObject]:
    return [obj for prefix in SUBSET_PREFIXES for obj in list_objects(prefix, transport)]


def list_objects(prefix: str, transport: Transport = HTTP) -> list[BucketObject]:
    objects: list[BucketObject] = []
    page_token = None
    while True:
        page = transport.fetch_json(_list_url(prefix, page_token))
        objects.extend(_to_bucket_object(item) for item in page.get("items", []))
        page_token = page.get("nextPageToken")
        if not page_token:
            return objects


def validate_chip_counts(objects: list[BucketObject]) -> None:
    chips_per_layer = _count_chips_per_layer(objects)
    miscounted_layers = {
        layer: chips_per_layer[layer]
        for layer in HAND_LABELED_LAYERS
        if chips_per_layer[layer] != EXPECTED_CHIP_COUNT
    }
    if miscounted_layers:
        details = ", ".join(f"{layer}: {n}" for layer, n in miscounted_layers.items())
        raise IncompleteDatasetError(f"expected {EXPECTED_CHIP_COUNT} chips per layer; {details}")


def destination_for(name: str, root: Path) -> Path:
    return root / name.removeprefix(VERSION_PREFIX)


def public_url(name: str) -> str:
    return PUBLIC_BASE + urllib.parse.quote(name)


def is_already_downloaded(path: Path, obj: BucketObject) -> bool:
    return (
        path.is_file() and path.stat().st_size == obj.size and _md5_of_file(path) == obj.md5_base64
    )


def download(obj: BucketObject, root: Path, transport: Transport = HTTP) -> Path:
    data = transport.fetch_bytes(public_url(obj.name))
    if _md5_of_bytes(data) != obj.md5_base64:
        raise ChecksumMismatchError(f"{obj.name}: MD5 mismatch after download")
    return _write_atomically(destination_for(obj.name, root), data)


def _missing_objects(objects: list[BucketObject], root: Path) -> list[BucketObject]:
    return [o for o in objects if not is_already_downloaded(destination_for(o.name, root), o)]


def _download_all(objects: list[BucketObject], root: Path, transport: Transport) -> None:
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(download, obj, root, transport) for obj in objects]
        for future in futures:
            future.result()


def _write_atomically(destination: Path, data: bytes) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, destination)
    return destination


def _list_url(prefix: str, page_token: str | None) -> str:
    query = {
        "prefix": prefix,
        "maxResults": "1000",
        "fields": "items(name,size,md5Hash),nextPageToken",
    }
    if page_token:
        query["pageToken"] = page_token
    return f"{LIST_API}?{urllib.parse.urlencode(query)}"


def _to_bucket_object(item: dict) -> BucketObject:
    return BucketObject(name=item["name"], size=int(item["size"]), md5_base64=item["md5Hash"])


def _count_chips_per_layer(objects: list[BucketObject]) -> Counter:
    return Counter(_hand_labeled_layer(o.name) for o in objects if o.name.endswith(".tif"))


def _hand_labeled_layer(name: str) -> str | None:
    if not name.startswith(HAND_LABELED_DIR):
        return None
    return name.removeprefix(HAND_LABELED_DIR).split("/", 1)[0]


def _md5_of_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        while chunk := file.read(MD5_READ_CHUNK):
            digest.update(chunk)
    return _base64_text(digest.digest())


def _md5_of_bytes(data: bytes) -> str:
    return _base64_text(hashlib.md5(data).digest())


def _base64_text(raw_digest: bytes) -> str:
    return base64.b64encode(raw_digest).decode()
