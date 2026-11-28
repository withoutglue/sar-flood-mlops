import base64
import hashlib
import urllib.parse
from pathlib import Path

import pytest

from sarflood.ingest import sen1floods11 as s1f
from sarflood.ingest.sen1floods11 import (
    BucketObject,
    ChecksumMismatchError,
    IncompleteDatasetError,
    Transport,
)


def md5_b64(data: bytes) -> str:
    return base64.b64encode(hashlib.md5(data).digest()).decode()


def bucket_object(name: str, data: bytes) -> BucketObject:
    return BucketObject(name=name, size=len(data), md5_base64=md5_b64(data))


def chip_name(layer: str, index: int) -> str:
    return f"{s1f.HAND_LABELED_DIR}{layer}/chip_{index}_{layer}.tif"


def complete_subset_files(short_layer: str | None = None) -> dict[str, bytes]:
    files = {}
    for layer in s1f.HAND_LABELED_LAYERS:
        count = s1f.EXPECTED_CHIP_COUNT - (1 if layer == short_layer else 0)
        files.update({chip_name(layer, i): f"{layer}-{i}".encode() for i in range(count)})
    files[f"{s1f.VERSION_PREFIX}Sen1Floods11_Metadata.geojson"] = b"{}"
    return files


class FakeBucket:
    """In-memory stand-in for the GCS JSON listing API and public object URLs."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.downloaded_names: list[str] = []

    @property
    def transport(self) -> Transport:
        return Transport(fetch_json=self.fetch_json, fetch_bytes=self.fetch_bytes)

    def fetch_json(self, url: str) -> dict:
        prefix = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["prefix"][0]
        names = [name for name in self.files if name.startswith(prefix)]
        return {"items": [self.item(name) for name in names]}

    def fetch_bytes(self, url: str) -> bytes:
        name = urllib.parse.unquote(url.removeprefix(s1f.PUBLIC_BASE))
        self.downloaded_names.append(name)
        return self.files[name]

    def item(self, name: str) -> dict:
        data = self.files[name]
        return {"name": name, "size": str(len(data)), "md5Hash": md5_b64(data)}


class TestSyncSubset:
    def test_first_sync_downloads_everything(self, tmp_path: Path):
        bucket = FakeBucket(complete_subset_files())

        report = s1f.sync_subset(tmp_path, bucket.transport)

        assert report == s1f.SyncReport(downloaded=len(bucket.files), skipped=0)
        assert (tmp_path / "Sen1Floods11_Metadata.geojson").read_bytes() == b"{}"

    def test_resync_only_replaces_corrupted_files(self, tmp_path: Path):
        bucket = FakeBucket(complete_subset_files())
        s1f.sync_subset(tmp_path, bucket.transport)
        corrupted = chip_name("LabelHand", 7)
        s1f.destination_for(corrupted, tmp_path).write_bytes(b"truncated")
        bucket.downloaded_names.clear()

        report = s1f.sync_subset(tmp_path, bucket.transport)

        assert report == s1f.SyncReport(downloaded=1, skipped=len(bucket.files) - 1)
        assert bucket.downloaded_names == [corrupted]

    def test_incomplete_bucket_downloads_nothing(self, tmp_path: Path):
        bucket = FakeBucket(complete_subset_files(short_layer="S1Hand"))

        with pytest.raises(IncompleteDatasetError):
            s1f.sync_subset(tmp_path, bucket.transport)

        assert bucket.downloaded_names == []


class TestListObjects:
    def test_follows_pagination_until_no_token(self):
        pages = {
            None: {"items": [{"name": "a", "size": "1", "md5Hash": "x"}], "nextPageToken": "t2"},
            "t2": {"items": [{"name": "b", "size": "2", "md5Hash": "y"}]},
        }
        requested_tokens = []

        def fake_fetch_json(url: str) -> dict:
            token = url.split("pageToken=")[1] if "pageToken=" in url else None
            requested_tokens.append(token)
            return pages[token]

        objects = s1f.list_objects("v1.1/x/", Transport(fetch_json=fake_fetch_json))

        assert [o.name for o in objects] == ["a", "b"]
        assert [o.size for o in objects] == [1, 2]
        assert requested_tokens == [None, "t2"]

    def test_empty_prefix_returns_no_objects(self):
        assert s1f.list_objects("v1.1/none/", Transport(fetch_json=lambda url: {})) == []


class TestPaths:
    def test_destination_strips_version_prefix(self, tmp_path: Path):
        name = "v1.1/data/flood_events/HandLabeled/S1Hand/Bolivia_1_S1Hand.tif"
        expected = tmp_path / "data/flood_events/HandLabeled/S1Hand/Bolivia_1_S1Hand.tif"
        assert s1f.destination_for(name, tmp_path) == expected

    def test_public_url_points_at_bucket(self):
        assert s1f.public_url("v1.1/a.json") == (
            "https://storage.googleapis.com/sen1floods11/v1.1/a.json"
        )


class TestIsAlreadyDownloaded:
    def test_missing_file_is_not_downloaded(self, tmp_path: Path):
        obj = bucket_object("v1.1/a.tif", b"data")
        assert not s1f.is_already_downloaded(tmp_path / "a.tif", obj)

    def test_matching_file_is_downloaded(self, tmp_path: Path):
        obj = bucket_object("v1.1/a.tif", b"data")
        (tmp_path / "a.tif").write_bytes(b"data")
        assert s1f.is_already_downloaded(tmp_path / "a.tif", obj)

    def test_corrupted_file_is_not_downloaded(self, tmp_path: Path):
        obj = bucket_object("v1.1/a.tif", b"data")
        (tmp_path / "a.tif").write_bytes(b"DATA")
        assert not s1f.is_already_downloaded(tmp_path / "a.tif", obj)


class TestDownload:
    def test_writes_verified_file(self, tmp_path: Path):
        obj = bucket_object("v1.1/sub/a.tif", b"payload")

        path = s1f.download(obj, tmp_path, Transport(fetch_bytes=lambda url: b"payload"))

        assert path == tmp_path / "sub/a.tif"
        assert path.read_bytes() == b"payload"
        assert not list(tmp_path.rglob("*.part"))

    def test_rejects_checksum_mismatch_and_leaves_no_file(self, tmp_path: Path):
        obj = bucket_object("v1.1/sub/a.tif", b"payload")

        with pytest.raises(ChecksumMismatchError):
            s1f.download(obj, tmp_path, Transport(fetch_bytes=lambda url: b"corrupted"))

        assert not [p for p in tmp_path.rglob("*") if p.is_file()]


class TestValidateChipCounts:
    def subset_objects(self, short_layer: str | None = None) -> list[BucketObject]:
        files = complete_subset_files(short_layer)
        return [bucket_object(name, data) for name, data in files.items()]

    def test_complete_subset_passes(self):
        s1f.validate_chip_counts(self.subset_objects())

    def test_layer_with_missing_chip_is_named_in_error(self):
        with pytest.raises(IncompleteDatasetError, match="LabelHand: 445"):
            s1f.validate_chip_counts(self.subset_objects(short_layer="LabelHand"))
