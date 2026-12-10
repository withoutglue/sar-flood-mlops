"""Download Sentinel-1 GRD products from Planetary Computer as SAFE folders.

`manifest.safe` is the list of files. The STAC asset list is not: for newer products it
omits the product annotation that xarray-sentinel and sarsen need. Planetary Computer stores
each file under a short name (`annotation/iw-vv.xml`), and the manifest lists the ESA name
(`annotation/s1c-iw-grd-vv-...-001.xml`). Each file is fetched by its short name and saved
under its ESA name, so the result is a SAFE folder the ESA tools open unchanged. Only
`measurement/` and `annotation/` are fetched; `preview/` and `support/` are not read by them.

Idempotent: a file whose size equals the remote size is skipped. Blobs carry no MD5, so every
download is checked against `Content-Length` before it replaces the destination.
"""

import os
import re
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sarflood.ingest.http import HTTP_TIMEOUT_S, get_json, retrying
from sarflood.ingest.product_search import GRD_COLLECTION, PC_STAC_URL

MANIFEST = "manifest.safe"
SAFE_SUFFIX = ".SAFE"
NEEDED_DIRS = ("measurement/", "annotation/")
COPY_CHUNK = 8 << 20
MANIFEST_HREF = re.compile(r'href="\./(?P<path>[^"]+)"')
# annotation/rfi/rfi-s1c-iw-grd-vv-20260111t031731-...-001.xml -> annotation/rfi/rfi-iw-vv.xml
ESA_NAME = re.compile(
    r"^(?P<dir>(?:.*/)?)(?P<kind>calibration-|noise-|rfi-)?s1[a-z]-(?P<mode>[a-z]{2})-grd-"
    r"(?P<pol>[a-z]{2})-.*\.(?P<ext>tiff|xml)$"
)


class BlobNotFoundError(FileNotFoundError):
    """A file listed in manifest.safe is not in Planetary Computer's storage."""


class IncompleteDownloadError(RuntimeError):
    """Fewer bytes arrived than the server announced in Content-Length."""


class BlobStore(Protocol):
    def size(self, url: str) -> int: ...

    def download(self, url: str, destination: Path) -> None: ...


@dataclass(frozen=True)
class ProductReport:
    safe_dir: Path
    downloaded: int
    skipped: int


@dataclass(frozen=True)
class GrdArchive:
    """Planetary Computer's GRD archive: STAC items locate a product, blobs hold its files."""

    store: BlobStore
    fetch_item: Callable[[str], dict]

    def download(self, product_id: str, dest_root: Path) -> ProductReport:
        folder_url = product_folder_url(self.fetch_item(product_id))
        safe_dir = dest_root / f"{folder_url.rsplit('/', 1)[1]}{SAFE_SUFFIX}"
        fetched = [self._fetch_if_changed(f"{folder_url}/{MANIFEST}", safe_dir / MANIFEST)]
        for esa_path in safe_files(manifest_paths((safe_dir / MANIFEST).read_text())):
            url = f"{folder_url}/{blob_path(esa_path)}"
            fetched.append(self._fetch_if_changed(url, safe_dir / esa_path))
        downloaded = sum(fetched)
        return ProductReport(safe_dir, downloaded=downloaded, skipped=len(fetched) - downloaded)

    def _fetch_if_changed(self, url: str, destination: Path) -> bool:
        if destination.is_file() and destination.stat().st_size == self.store.size(url):
            return False
        self.store.download(url, destination)
        return True


def product_folder_url(item: dict) -> str:
    """Unsigned URL of the product's folder in blob storage, taken from the manifest asset."""
    manifest_href = item["assets"]["safe-manifest"]["href"].split("?")[0]
    return manifest_href.removesuffix(f"/{MANIFEST}")


def manifest_paths(manifest_xml: str) -> list[str]:
    return [match["path"] for match in MANIFEST_HREF.finditer(manifest_xml)]


def safe_files(listed_paths: list[str]) -> list[str]:
    return [path for path in listed_paths if path.startswith(NEEDED_DIRS)]


def blob_path(esa_path: str) -> str:
    esa = ESA_NAME.match(esa_path)
    if not esa:
        return esa_path
    return f"{esa['dir']}{esa['kind'] or ''}{esa['mode']}-{esa['pol']}.{esa['ext']}"


def parity_product_ids(config: dict) -> list[str]:
    return [product["product_id"] for chip in config["chips"] for product in chip["products"]]


def inference_product_ids(config: dict) -> list[str]:
    return [entry["product"]["product_id"] for entry in config["products"]]


def fetch_planetary_computer_item(product_id: str) -> dict:
    return get_json(f"{PC_STAC_URL}/collections/{GRD_COLLECTION}/items/{product_id}")


class SignedBlobStore:
    """Planetary Computer blobs; each request URL gets a fresh SAS signature."""

    def __init__(self, sign: Callable[[str], str] | None = None):
        self._sign = sign or _planetary_computer_sign
        self._head = retrying(self._head_once)

    def size(self, url: str) -> int:
        with _not_found_as(url):
            return self._head(url)

    def download(self, url: str, destination: Path) -> None:
        with _not_found_as(url):
            retrying(lambda signed_url: self._download_once(signed_url, destination))(url)

    def _head_once(self, url: str) -> int:
        request = urllib.request.Request(self._sign(url), method="HEAD")
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            return int(response.headers["Content-Length"])

    def _download_once(self, url: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        with urllib.request.urlopen(self._sign(url), timeout=HTTP_TIMEOUT_S) as response:
            expected = int(response.headers["Content-Length"])
            with partial.open("wb") as file:
                shutil.copyfileobj(response, file, COPY_CHUNK)
        if partial.stat().st_size != expected:
            raise IncompleteDownloadError(f"{url}: {partial.stat().st_size} of {expected} bytes")
        os.replace(partial, destination)


@contextmanager
def _not_found_as(url: str) -> Iterator[None]:
    try:
        yield
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise BlobNotFoundError(url) from error
        raise


def _planetary_computer_sign(url: str) -> str:
    import planetary_computer  # local import: only the Roihu container has it

    return planetary_computer.sign_url(url)
