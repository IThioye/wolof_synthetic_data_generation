import hashlib
import json

import pandas as pd
import pytest

from scripts import finetune_oolel_lora_cv as cv
from scripts import prepare_oolel_lora as setup
from src.generation.oolel_baseline import prepare_oolel


def pool():
    return pd.DataFrame({"source_id": ["a", "b"], "source_text": ["kh", "gn"],
                         "target_text": ["x", "ñ"], "video_url": ["v1", "v2"]})


def test_snapshot_tracks_text_and_order():
    original = pool()
    assert setup.pool_snapshot(original) == setup.pool_snapshot(original.copy())
    assert setup.pool_snapshot(original) != setup.pool_snapshot(original.iloc[::-1])
    changed = original.copy()
    changed.loc[0, "target_text"] = "different"
    assert setup.pool_snapshot(original) != setup.pool_snapshot(changed)


def test_resume_requires_same_data_and_recipe(tmp_path):
    protocol = {"synthetic": ["none"], "epochs": 3, "model_path": "computer-A", "local_files_only": True}
    saved = cv.ensure_resume_protocol(tmp_path, protocol, pool())
    (tmp_path / "protocol.json").write_text(json.dumps(saved), encoding="utf-8")
    (tmp_path / cv.RESULT_FILE).write_text("{}\n", encoding="utf-8")
    assert cv.ensure_resume_protocol(tmp_path, dict(protocol, model_path="computer-B"), pool())
    for settings, data in [(dict(protocol, epochs=4), pool()), (protocol, pool().iloc[::-1])]:
        with pytest.raises(ValueError, match="NEW --run-name"):
            cv.ensure_resume_protocol(tmp_path, settings, data)


def test_legacy_results_are_not_silently_reused(tmp_path):
    (tmp_path / cv.RESULT_FILE).write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="legacy"):
        cv.ensure_resume_protocol(tmp_path, {"synthetic": ["none"]}, pool())


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_m4_write_is_verified_and_idempotent(tmp_path, ending):
    raw = pd.DataFrame({"wo": ["ñëw"], "non_standardized": ["<NON_STANDARD>gnow</NON_STANDARD>"]})
    expected, _ = prepare_oolel(raw, revision="pinned")
    content = expected.to_csv(index=False, lineterminator=ending).encode("utf-8")
    manifest = {"revision": "pinned", "output_sha256": hashlib.sha256(content).hexdigest()}
    path = tmp_path / "m4.csv"
    setup.write_verified_m4(raw, path, manifest)
    setup.write_verified_m4(raw, path, manifest)
    assert path.read_bytes() == content
    path.write_bytes(b"user data")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        setup.write_verified_m4(raw, path, manifest)
    assert path.read_bytes() == b"user data"


def test_changed_synthetic_data_blocks_resume(tmp_path, monkeypatch):
    from src.modeling.benchmark_data import METHOD_PATHS
    synthetic = tmp_path / "synthetic.csv"
    synthetic.write_bytes(b"first")
    monkeypatch.setitem(METHOD_PATHS, "m4", synthetic)
    settings = {"synthetic": ["m4"], "epochs": 3}
    saved = cv.ensure_resume_protocol(tmp_path, settings, pool())
    (tmp_path / "protocol.json").write_text(json.dumps(saved), encoding="utf-8")
    (tmp_path / cv.RESULT_FILE).write_text("{}\n", encoding="utf-8")
    synthetic.write_bytes(b"changed")
    with pytest.raises(ValueError, match="NEW --run-name"):
        cv.ensure_resume_protocol(tmp_path, settings, pool())


def test_m4_bad_regeneration_does_not_write(tmp_path):
    raw = pd.DataFrame({"wo": ["ñëw"], "non_standardized": ["gnow"]})
    path = tmp_path / "m4.csv"
    with pytest.raises(ValueError, match="checksum mismatch"):
        setup.write_verified_m4(raw, path, {"revision": "pinned", "output_sha256": "wrong"})
    assert not path.exists()


def test_model_checksum_without_downloading(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fixture")
    monkeypatch.setattr(setup, "MODEL_SHA256", hashlib.sha256(b"fixture").hexdigest())
    assert setup.verify_model(tmp_path)["path"] == str(tmp_path)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        setup.verify_model(tmp_path)
