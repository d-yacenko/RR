from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from rr.weights import RRWeights, RRLiteWeights, read_state_dict, sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("spec", [RRWeights.DEFAULT, RRLiteWeights.DEFAULT])
def test_staged_checksum(spec):
    staged = ROOT / "release_assets" / spec.filename
    if not staged.exists():
        spec.get_state_dict()
        staged = Path(torch.hub.get_dir()) / "checkpoints" / spec.filename
    assert sha256(staged) == spec.sha256


def test_hash_checked_before_deserialization(tmp_path):
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"not a checkpoint")
    with patch("torch.load") as loader:
        with pytest.raises(RuntimeError, match="SHA256"):
            read_state_dict(bad, expected_sha256="0" * 64)
        loader.assert_not_called()


def test_invalid_payload_rejected(tmp_path):
    path = tmp_path / "metadata.pth"
    torch.save({"metadata": "no tensor weights"}, path)
    with pytest.raises(ValueError):
        read_state_dict(path)


def test_download_verifies_and_reuses_cache(tmp_path):
    source = tmp_path / "source.pth"
    torch.save({"weight": torch.ones(2)}, source)
    spec = replace(RRWeights.DEFAULT, filename="download-test.pth", sha256=sha256(source))

    def download(url, destination, progress=True):
        Path(destination).write_bytes(source.read_bytes())

    with patch("torch.hub.download_url_to_file", side_effect=download) as downloader:
        a = spec.get_state_dict(cache_dir=tmp_path)
        b = spec.get_state_dict(cache_dir=tmp_path)
        assert set(a) == set(b)
        assert downloader.call_count == 1
    assert not list(tmp_path.glob("*.partial"))


def test_bad_download_leaves_no_cache(tmp_path):
    spec = replace(RRWeights.DEFAULT, filename="bad-download.pth")
    with patch("torch.hub.download_url_to_file", side_effect=lambda url, dst, **kw: Path(dst).write_bytes(b"bad")):
        with pytest.raises(RuntimeError, match="SHA256"):
            spec.get_state_dict(cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
