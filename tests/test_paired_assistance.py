import csv
import json

import pytest

from src.annotation import paired_assistance as paired
from src.annotation.oolel_assistance import text_sha256


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_cache_pairing_and_latest_review_export(tmp_path):
    candidates = [dict(source_index=i,comment=t,comment_sha256=text_sha256(t))
                  for i,t in enumerate(["diaxal", "wax", "ken"])]
    write(tmp_path/"oolel_candidates.csv", candidates)
    for model, rev, filename, predictions in [
            (paired.MODEL,paired.ADAPTER,"oolel_suggestions",["jaxal","wax","kenn"]),
            (paired.MONO,"local","monoise_suggestions",["diaxal","wax"])]:
        write(tmp_path/f"{filename}.csv", [dict(source_index=i,
            comment_sha256=candidates[i]["comment_sha256"], model_id=model,
            requested_revision=rev,status="success",suggestion=t) for i,t in enumerate(predictions)])
    path, count = paired.pair_caches(tmp_path)
    assert count == 2 and read(path)[0]["mono_raw"] == "diaxal"
    review = dict(source_index=0,comment="diaxal",auto_suggestion="jaxal",manual_formal_wolof="jaaxal",
                  status="keep",video_url="video",token_corrections_json=json.dumps([{}]))
    write(tmp_path/"gold_annotations.csv", [
        dict(review,manual_formal_wolof="jaxal"), review, dict(review, source_index=1,status="skip_uncertain")])
    assert paired.export_reviews(tmp_path) == (1,1)
    assert read(tmp_path/"gate_disagreements.csv")[0]["label"] == "NONE"
    assert read(tmp_path/"gate_reviewed_sentences.csv")[0]["human"] == "jaaxal"
    candidates[0]["comment"] = "stale"
    write(tmp_path/"oolel_candidates.csv", candidates)
    with pytest.raises(ValueError,match="hash"):
        paired.pair_caches(tmp_path)
