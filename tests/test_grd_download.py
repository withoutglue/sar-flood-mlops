from pathlib import Path

import pytest

from sarflood.ingest.grd_download import (
    GrdArchive,
    UnmappedFileError,
    inference_product_ids,
    manifest_paths,
    original_path,
    parity_product_ids,
    product_files,
)

PRODUCT_ID = "S1B_IW_GRDH_1SDV_20180918T181833_20180918T181908_012773_017943"
FOLDER = f"{PRODUCT_ID}_548B"
BLOB = f"https://blob.example/s1-grd/GRD/2018/9/18/IW/DV/{FOLDER}"
STEM = "s1b-iw-grd-{pol}-20180918t181833-20180918t181908-012773-017943-00{n}"
VH, VV = STEM.format(pol="vh", n=2), STEM.format(pol="vv", n=1)

MANIFEST_PATHS = [
    f"annotation/calibration/calibration-{VH}.xml",
    f"annotation/calibration/calibration-{VV}.xml",
    f"annotation/calibration/noise-{VH}.xml",
    f"annotation/calibration/noise-{VV}.xml",
    f"annotation/{VH}.xml",
    f"annotation/{VV}.xml",
    f"measurement/{VH}.tiff",
    f"measurement/{VV}.tiff",
    "preview/quick-look.png",
]
MANIFEST_XML = (
    "<xfdu><dataObjectSection>"
    + "".join(f'<fileLocation locatorType="URL" href="./{p}"/>' for p in MANIFEST_PATHS)
    + "</dataObjectSection></xfdu>"
)

PC_FILES = {
    "safe-manifest": "manifest.safe",
    "vh": "measurement/iw-vh.tiff",
    "vv": "measurement/iw-vv.tiff",
    "schema-product-vh": "annotation/iw-vh.xml",
    "schema-calibration-vv": "annotation/calibration/calibration-iw-vv.xml",
    "schema-noise-vh": "annotation/calibration/noise-iw-vh.xml",
    "thumbnail": "preview/quick-look.png",
}


def stac_item() -> dict:
    assets = {key: {"href": f"{BLOB}/{path}"} for key, path in PC_FILES.items()}
    assets["tilejson"] = {"href": "https://pc.example/api/data/v1/item/tilejson.json"}
    return {"id": PRODUCT_ID, "assets": assets}


class FakeBlobStore:
    def __init__(self, contents: dict[str, bytes]):
        self.contents = contents
        self.downloaded: list[str] = []

    def size(self, url: str) -> int:
        return len(self.contents[url])

    def download(self, url: str, destination: Path) -> None:
        self.downloaded.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.contents[url])


def blob_contents() -> dict[str, bytes]:
    contents = {f"{BLOB}/{path}": f"<{path}>".encode() for path in PC_FILES.values()}
    contents[f"{BLOB}/manifest.safe"] = MANIFEST_XML.encode()
    return contents


@pytest.fixture
def store() -> FakeBlobStore:
    return FakeBlobStore(blob_contents())


@pytest.fixture
def archive(store: FakeBlobStore) -> GrdArchive:
    return GrdArchive(store=store, fetch_item=lambda product_id: stac_item())


class TestManifestPaths:
    def test_lists_file_locations_without_leading_dot(self):
        assert manifest_paths(MANIFEST_XML) == MANIFEST_PATHS


class TestOriginalPath:
    @pytest.mark.parametrize(
        "pc_path, expected",
        [
            ("measurement/iw-vh.tiff", f"measurement/{VH}.tiff"),
            ("annotation/iw-vv.xml", f"annotation/{VV}.xml"),
            (
                "annotation/calibration/calibration-iw-vv.xml",
                f"annotation/calibration/calibration-{VV}.xml",
            ),
            ("annotation/calibration/noise-iw-vh.xml", f"annotation/calibration/noise-{VH}.xml"),
            ("preview/quick-look.png", "preview/quick-look.png"),
            ("manifest.safe", "manifest.safe"),
        ],
    )
    def test_maps_planetary_computer_names_back_to_manifest_names(self, pc_path, expected):
        assert original_path(pc_path, MANIFEST_PATHS) == expected

    def test_renamed_file_missing_from_manifest_raises(self):
        with pytest.raises(UnmappedFileError, match="iw-hh.tiff"):
            original_path("measurement/iw-hh.tiff", MANIFEST_PATHS)


class TestProductFiles:
    def test_keeps_only_files_inside_the_product_folder(self):
        folder, files = product_files(stac_item())
        assert folder == FOLDER
        assert sorted(path for _, path in files) == sorted(PC_FILES.values())


class TestGrdArchiveDownload:
    def test_rebuilds_the_safe_folder_with_original_names(self, archive, tmp_path: Path):
        report = archive.download(PRODUCT_ID, tmp_path)
        assert report.safe_dir == tmp_path / f"{FOLDER}.SAFE"
        assert (
            report.safe_dir / f"measurement/{VH}.tiff"
        ).read_bytes() == b"<measurement/iw-vh.tiff>"
        assert (report.safe_dir / "manifest.safe").read_text() == MANIFEST_XML
        assert (report.downloaded, report.skipped) == (len(PC_FILES), 0)

    def test_second_run_downloads_nothing(self, archive, store, tmp_path: Path):
        archive.download(PRODUCT_ID, tmp_path)
        store.downloaded.clear()
        report = archive.download(PRODUCT_ID, tmp_path)
        assert store.downloaded == []
        assert (report.downloaded, report.skipped) == (0, len(PC_FILES))

    def test_file_with_wrong_size_is_downloaded_again(self, archive, store, tmp_path: Path):
        report = archive.download(PRODUCT_ID, tmp_path)
        (report.safe_dir / f"measurement/{VV}.tiff").write_bytes(b"truncated")
        store.downloaded.clear()
        archive.download(PRODUCT_ID, tmp_path)
        assert store.downloaded == [f"{BLOB}/measurement/iw-vv.tiff"]


class TestProductIdsFromConfigs:
    def test_parity_config_lists_every_scene_of_every_chip(self):
        config = {"chips": [{"scenes": [{"product_id": "A"}, {"product_id": "B"}]}]}
        assert parity_product_ids(config) == ["A", "B"]

    def test_inference_config_lists_each_scene(self):
        config = {"scenes": [{"scene": {"product_id": "C"}}, {"scene": {"product_id": "D"}}]}
        assert inference_product_ids(config) == ["C", "D"]
