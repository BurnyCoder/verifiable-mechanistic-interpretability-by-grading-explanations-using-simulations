from hashlib import sha256
import pytest
from scripts.december.restore import source, restore


def test_paired_and_historical_uris_are_distinct():
    assert source("runs/paired/pair003/pair003-a1/work_out/weights.npz")[1] == \
        "paired/replacements/pair003/pair003-a1/work_out/weights.npz"
    assert source("runs/paired/compiler/T1-clock.npz")[1] == "paired/compiler/T1-clock.npz"
    assert source("runs/other/work_out/weights.npz")[1] == "replacements/other/weights.npz"
    with pytest.raises(ValueError):
        source("../secrets")


def test_restore_never_overwrites_or_silently_trusts_corruption(tmp_path,monkeypatch):
    cache = tmp_path/"cache.npz"
    cache.write_bytes(b"synthetic")
    local = "runs/paired/compiler/T0-clock.npz"
    monkeypatch.setattr("scripts.december.restore.hf_hub_download",lambda **kw: cache)
    expected = {local:sha256(cache.read_bytes()).hexdigest()}
    with pytest.raises(ValueError):
        restore(tmp_path, {local:"0"*64},"abc")
    assert not (tmp_path/local).exists()
    restore(tmp_path,expected,"abc")
    restore(tmp_path,expected,"abc")
    (tmp_path/local).write_bytes(b"untrusted")
    with pytest.raises(ValueError):
        restore(tmp_path,expected,"abc")
    assert (tmp_path/local).read_bytes()==b"untrusted"
