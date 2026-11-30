"""Download Sentinel-1 GRD products from Planetary Computer as SAFE folders.

Planetary Computer stores each product's files under short names (`measurement/iw-vh.tiff`),
but `manifest.safe`, which xarray-sentinel and sarsen read, lists the original ESA names
(`measurement/s1b-iw-grd-vh-...-002.tiff`). Files are therefore saved under their manifest
names, so the result is a SAFE folder the ESA tools open unchanged.

Idempotent: a file whose size equals the remote size is skipped. Blobs carry no MD5, so every
download is checked against `Content-Length` before it replaces the destination.
"""

import os
import re
import shutil
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sarflood.ingest.http import HTTP_TIMEOUT_S, get_json, retrying
from sarflood.ingest.scene_search import GRD_COLLECTION, PC_STAC_URL

MANIFEST = "manifest.safe"
SAFE_SUFFIX = ".SAFE"
COPY_CHUNK = 8 << 20
MANIFEST_HREF = re.compile(r'href="\./(?P<path>[^"]+)"')
# measurement/iw-vh.tiff, annotation/calibration/noise-iw-vv.xml, ...
PC_SHORT_NAME = re.compile(
    r"^(?P<dir>(?:.*/)?)(?P<kind>calibration-|noise-)?(?P<mode>[a-z]{2})-(?P<pol>[a-z]{2})"
    r"\.(?P<ext>tiff|xml)$"
)
# measurement/s1b-iw-grd-vh-20180918t181833-...-002.tiff, ...
ESA_NAME = re.compile(
    r"^(?P<dir>(?:.*/)?)(?P<kind>calibration-|noise-)?s1[a-z]-(?P<mode>[a-z]{2})-grd-"
    r"(?P<pol>[a-z]{2})-.*\.(?P<ext>tiff|xml)$"
)


class UnmappedFileError(LookupError):
    """A renamed Planetary Computer file has no counterpart in manifest.safe."""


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
    """Planetary Computer's GRD archive: STAC items for metadata, blobs for the files."""

    store: BlobStore
    fetch_item: Callable[[str], dict]

    def download(self, product_id: str, dest_root: Path) -> ProductReport:
        folder, files = product_files(self.fetch_item(product_id))
        safe_dir = dest_root / f"{folder}{SAFE_SUFFIX}"
        manifest_url = next(url for url, path in files if path == MANIFEST)
        manifest_was_fetched = self._fetch_if_changed(manifest_url, safe_dir / MANIFEST)
        listed = manifest_paths((safe_dir / MANIFEST).read_text())
        fetched = [
            self._fetch_if_changed(url, safe_dir / original_path(path, listed))
            for url, path in files
            if path != MANIFEST
        ]
        downloaded = sum(fetched) + manifest_was_fetched
        return ProductReport(safe_dir, downloaded=downloaded, skipped=len(files) - downloaded)

    def _fetch_if_changed(self, url: str, destination: Path) -> bool:
        if destination.is_file() and destination.stat().st_size == self.store.size(url):
            return False
        self.store.download(url, destination)
        return True


def product_files(item: dict) -> tuple[str, list[tuple[str, str]]]:
    """The product's folder name and its (URL, path inside the folder) pairs."""
    folder = _product_folder(item)
    files = [
        (asset["href"].split("?")[0], _path_inside(asset["href"], folder))
        for asset in item["assets"].values()
        if f"/{folder}/" in asset["href"]
    ]
    return folder, files


def manifest_paths(manifest_xml: str) -> list[str]:
    return [match["path"] for match in MANIFEST_HREF.finditer(manifest_xml)]


def original_path(pc_path: str, listed_paths: list[str]) -> str:
    short = PC_SHORT_NAME.match(pc_path)
    if pc_path in listed_paths or not short:
        return pc_path
    for listed in listed_paths:
        esa = ESA_NAME.match(listed)
        if esa and _same_file_kind(short, esa):
            return listed
    raise UnmappedFileError(f"{pc_path}: no matching file in {MANIFEST}")


def parity_product_ids(config: dict) -> list[str]:
    return [scene["product_id"] for chip in config["chips"] for scene in chip["scenes"]]


def inference_product_ids(config: dict) -> list[str]:
    return [entry["scene"]["product_id"] for entry in config["scenes"]]


def fetch_planetary_computer_item(product_id: str) -> dict:
    return get_json(f"{PC_STAC_URL}/collections/{GRD_COLLECTION}/items/{product_id}")


class SignedBlobStore:
    """Planetary Computer blobs; each request URL gets a fresh SAS signature."""

    def __init__(self, sign: Callable[[str], str] | None = None):
        self._sign = sign or _planetary_computer_sign
        self._head = retrying(self._head_once)

    def size(self, url: str) -> int:
        return self._head(url)

    def download(self, url: str, destination: Path) -> None:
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


def _planetary_computer_sign(url: str) -> str:
    import planetary_computer  # local import: only the Roihu container has it

    return planetary_computer.sign_url(url)


def _product_folder(item: dict) -> str:
    manifest_href = next(
        asset["href"] for asset in item["assets"].values() if f"/{MANIFEST}" in asset["href"]
    )
    return manifest_href.split("?")[0].split("/")[-2]


def _path_inside(href: str, folder: str) -> str:
    return href.split("?")[0].split(f"/{folder}/", 1)[1]


def _same_file_kind(short: re.Match, esa: re.Match) -> bool:
    return all(short[group] == esa[group] for group in ("dir", "kind", "mode", "pol", "ext"))
