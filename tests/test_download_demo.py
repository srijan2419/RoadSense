"""Offline tests for the release installer."""

import hashlib
import zipfile
import pytest
from tools.download_demo import restore


def sample(tmp_path, payload=b"demo", extra=""):
    (tmp_path / "docs").mkdir()
    record = hashlib.sha256(b"demo").hexdigest() + "  data/source.mp4\n"
    (tmp_path / "docs/demo-files.sha256").write_text(record + extra)
    archive = tmp_path / "example.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("RoadSense/data/source.mp4", payload)
        z.writestr("RoadSense/launch.py", b"ignore")
        z.writestr("RoadSense/../ignore", b"ignore")
    return archive


def test_allowlisted_copy_is_repeatable(tmp_path):
    archive = sample(tmp_path)
    restore(tmp_path, archive)
    assert (tmp_path / "data/source.mp4").read_bytes() == b"demo"
    assert not (tmp_path / "launch.py").exists() and not (tmp_path / "ignore").exists()
    restore(tmp_path, tmp_path / "missing.zip")


def test_no_overwrite(tmp_path):
    archive = sample(tmp_path)
    (tmp_path / "data").mkdir()
    media = tmp_path / "data/source.mp4"
    media.write_bytes(b"local")
    with pytest.raises(ValueError, match="Existing files"):
        restore(tmp_path, archive)
    assert media.read_bytes() == b"local"


def test_hash_mismatch_stops_installation(tmp_path):
    archive = sample(tmp_path, b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore(tmp_path, archive)
    assert not (tmp_path / "data").exists()


def test_manifest_must_stay_in_asset_directories(tmp_path):
    archive = sample(tmp_path, extra="0" * 64 + "  data/../launch.py\n")
    with pytest.raises(ValueError, match="Unexpected path"):
        restore(tmp_path, archive)
    assert not (tmp_path / "data").exists()
