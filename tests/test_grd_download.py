from pathlib import Path

import pytest

from sarflood.ingest.grd_download import (
    BlobNotFoundError,
    GrdArchive,
    blob_path,
    inference_product_ids,
    manifest_paths,
    parity_product_ids,
    product_folder_url,
    safe_files,
)

PRODUCT_ID = "S1C_IW_GRDH_1SDV_20260111T031731_20260111T031800_005850_00BB7B"
FOLDER = f"{PRODUCT_ID}_D3C3"
BLOB = f"https://blob.example/s1-grd/GRD/2026/1/11/IW/DV/{FOLDER}"
STEM = "s1c-iw-grd-{pol}-20260111t031731-20260111t031800-005850-00bb7b-00{n}"
VH, VV = STEM.format(pol="vh", n=2), STEM.format(pol="vv", n=1)

# ESA path in manifest.safe -> short blob name Planetary Computer stores it under
NEEDED = {
    f"annotation/calibration/calibration-{VV}.xml": "annotation/calibration/calibration-iw-vv.xml",
    f"annotation/calibration/noise-{VH}.xml": "annotation/calibration/noise-iw-vh.xml",
    f"annotation/rfi/rfi-{VV}.xml": "annotation/rfi/rfi-iw-vv.xml",
    f"annotation/{VV}.xml": "annotation/iw-vv.xml",
    f"annotation/{VH}.xml": "annotation/iw-vh.xml",
    f"measurement/{VV}.tiff": "measurement/iw-vv.tiff",
    f"measurement/{VH}.tiff": "measurement/iw-vh.tiff",
}
NOT_NEEDED = ["preview/quick-look.png", "support/s1-level-1-product.xsd"]
MANIFEST_XML = (
    "<xfdu><dataObjectSection>"
    + "".join(f'<fileLocation href="./{path}"/>' for path in [*NEEDED, *NOT_NEEDED])
    + "</dataObjectSection></xfdu>"
)


def stac_item() -> dict:
    """Like the real S1C items: the product annotation is missing from the asset list."""
    return {
        "id": PRODUCT_ID,
        "assets": {
            "safe-manifest": {"href": f"{BLOB}/manifest.safe?st=sas"},
            "schema-product-vv": {"href": f"{BLOB}/annotation/rfi/rfi-iw-vv.xml"},
            "tilejson": {"href": "https://pc.example/api/data/v1/item/tilejson.json"},
        },
    }


class FakeBlobStore:
    def __init__(self, contents: dict[str, bytes]):
        self.contents = contents
        self.downloaded: list[str] = []

    def size(self, url: str) -> int:
        if url not in self.contents:
            raise BlobNotFoundError(url)
        return len(self.contents[url])

    def download(self, url: str, destination: Path) -> None:
        if url not in self.contents:
            raise BlobNotFoundError(url)
        self.downloaded.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.contents[url])


def blob_contents() -> dict[str, bytes]:
    contents = {f"{BLOB}/{short}": f"<{short}>".encode() for short in NEEDED.values()}
    contents[f"{BLOB}/manifest.safe"] = MANIFEST_XML.encode()
    return contents


@pytest.fixture
def store() -> FakeBlobStore:
    return FakeBlobStore(blob_contents())


@pytest.fixture
def archive(store: FakeBlobStore) -> GrdArchive:
    return GrdArchive(store=store, fetch_item=lambda product_id: stac_item())


class TestBlobPath:
    @pytest.mark.parametrize("esa_path, short_path", NEEDED.items())
    def test_maps_esa_names_to_planetary_computer_short_names(self, esa_path, short_path):
        assert blob_path(esa_path) == short_path

    def test_other_files_keep_their_path(self):
        assert blob_path("preview/quick-look.png") == "preview/quick-look.png"


class TestManifest:
    def test_lists_file_locations_without_leading_dot(self):
        assert manifest_paths(MANIFEST_XML) == [*NEEDED, *NOT_NEEDED]

    def test_safe_files_are_measurement_and_annotation_only(self):
        assert safe_files(manifest_paths(MANIFEST_XML)) == list(NEEDED)


def test_product_folder_url_comes_from_the_manifest_asset_without_signature():
    assert product_folder_url(stac_item()) == BLOB


class TestGrdArchiveDownload:
    def test_rebuilds_the_safe_folder_from_the_manifest(self, archive, tmp_path: Path):
        report = archive.download(PRODUCT_ID, tmp_path)
        assert report.safe_dir == tmp_path / f"{FOLDER}.SAFE"
        assert (report.safe_dir / f"annotation/{VV}.xml").read_bytes() == b"<annotation/iw-vv.xml>"
        assert (report.safe_dir / "manifest.safe").read_text() == MANIFEST_XML
        assert (report.downloaded, report.skipped) == (len(NEEDED) + 1, 0)

    def test_second_run_downloads_nothing(self, archive, store, tmp_path: Path):
        archive.download(PRODUCT_ID, tmp_path)
        store.downloaded.clear()
        report = archive.download(PRODUCT_ID, tmp_path)
        assert store.downloaded == []
        assert (report.downloaded, report.skipped) == (0, len(NEEDED) + 1)

    def test_file_with_wrong_size_is_downloaded_again(self, archive, store, tmp_path: Path):
        report = archive.download(PRODUCT_ID, tmp_path)
        (report.safe_dir / f"measurement/{VV}.tiff").write_bytes(b"truncated")
        store.downloaded.clear()
        archive.download(PRODUCT_ID, tmp_path)
        assert store.downloaded == [f"{BLOB}/measurement/iw-vv.tiff"]

    def test_file_listed_in_manifest_but_missing_from_storage_raises(self, store, tmp_path):
        del store.contents[f"{BLOB}/annotation/iw-vh.xml"]
        archive = GrdArchive(store=store, fetch_item=lambda product_id: stac_item())
        with pytest.raises(BlobNotFoundError, match="iw-vh.xml"):
            archive.download(PRODUCT_ID, tmp_path)


class TestProductIdsFromConfigs:
    def test_parity_config_lists_every_product_of_every_chip(self):
        config = {"chips": [{"products": [{"product_id": "A"}, {"product_id": "B"}]}]}
        assert parity_product_ids(config) == ["A", "B"]

    def test_inference_config_lists_each_product(self):
        config = {"products": [{"product": {"product_id": "C"}}, {"product": {"product_id": "D"}}]}
        assert inference_product_ids(config) == ["C", "D"]
