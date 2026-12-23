import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.build_annotation_source_pool import build_pool
from src.annotation import annotation_core
from src.annotation.oolel_assistance import annotation_history_keys, select_new_candidates


def test_legacy_prefix_is_preserved_and_additions_are_text_unique():
    clean = pd.DataFrame({"clean_comment": ["old one", "new text", "old two", "NEW TEXT!"],
                          "video_url": ["v0", "v1", "v2", "v3"]})
    legacy = pd.DataFrame({"source_index": [2, 0], "clean_comment": ["old two corrected", "old one"],
                           "video_url": ["v2", "v0"], "is_informally_code_switched": [True, True]})
    result, metadata = build_pool(legacy, clean)
    pd.testing.assert_frame_equal(result.iloc[:2][legacy.columns], legacy, check_dtype=False)
    assert result.source_index.tolist() == [2, 0, 1]
    assert result.iloc[2].is_informally_code_switched == ""
    assert metadata["legacy_text_differs_from_clean_ids"] == [2]
    assert not metadata["new_rows_language_screened"]


def test_historical_duplicate_prefix_stays_but_new_duplicates_do_not():
    clean = pd.DataFrame({"clean_comment": ["same text", "same text!", "new text", "SAME TEXT"],
                          "video_url": ["v"] * 4})
    legacy = clean.iloc[:2].reset_index(names="source_index")
    result, metadata = build_pool(legacy, clean)
    assert result.source_index.tolist() == [0, 1, 2]
    assert metadata["legacy_duplicate_texts_retained"] == 1


def test_renumbered_corpus_is_rejected():
    clean = pd.DataFrame({"source_index": [0], "clean_comment": ["one"], "video_url": ["v1"]})
    legacy = clean.assign(video_url="different video")
    with pytest.raises(ValueError, match="different videos"):
        build_pool(legacy, clean)
    with pytest.raises(ValueError, match="unique nonnegative"):
        build_pool(pd.concat([clean, clean]), clean)


def test_expanded_default_wins_over_old_classifier_files(tmp_path, monkeypatch):
    source = tmp_path / "filtered.csv"
    pd.DataFrame({"source_index": [900, 2], "clean_comment": ["new video", "old video"],
                  "video_url": ["new", "old"]}).to_csv(source, index=False)
    checkpoint = tmp_path / "checkpoint.csv"
    clean = tmp_path / "clean.csv"
    checkpoint.write_text("index,is_informally_code_switched\n0,True\n", encoding="utf-8")
    clean.write_text("clean_comment,video_url\nobsolete,old\n", encoding="utf-8")
    monkeypatch.delenv("PFE_ANNOTATION_BATCH_CANDIDATES_PATH", raising=False)
    monkeypatch.setattr(annotation_core, "DEFAULT_COMMENTS_PATH", source)
    monkeypatch.setattr(annotation_core, "CHECKPOINT_PATH", checkpoint)
    monkeypatch.setattr(annotation_core, "CLEAN_COMMENTS_PATH", clean)
    result = annotation_core.load_comments().set_index("source_index")
    assert set(result.index) == {900, 2}
    assert result.loc[900, "clean_comment"] == "new video"


def test_reviewed_and_queued_comments_are_not_offered_again(tmp_path):
    pd.DataFrame([{"source_index": 9, "comment": "discarded text", "status": "discard_uninteresting"}]).to_csv(
        tmp_path / "gold_annotations.csv", index=False)
    campaign = tmp_path / "campaigns" / "existing"
    campaign.mkdir(parents=True)
    pd.DataFrame([{"source_index": 7, "comment": "queued text"}]).to_csv(
        campaign / "oolel_candidates.csv", index=False)
    ids, keys = annotation_history_keys([tmp_path])
    comments = pd.DataFrame({"source_index": [9, 7, 99, 100, 800],
                             "clean_comment": ["discarded text", "queued text", "DISCARDED TEXT!",
                                               "QUEUED TEXT!", "new useful text"], "video_url": ["v"] * 5})
    rows = select_new_candidates(comments, annotated_ids=ids, existing_candidate_ids=set(),
                                 excluded_comment_keys=keys, limit=20)
    assert [row["source_index"] for row in rows] == [800]


def test_committed_pool_integrity():
    root = Path(__file__).resolve().parents[1]
    path = root / "data/filtered_data.csv"
    manifest = json.loads((root / "data/filtered_data_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_text(encoding="utf-8-sig").encode()).hexdigest() == manifest["csv_normalized_sha256"]
    pool = pd.read_csv(path, keep_default_na=False)
    legacy = pd.read_csv(root / manifest["legacy_snapshot"], keep_default_na=False)
    assert pool.source_index.is_unique and len(pool) == manifest["total_rows"]
    assert pool.video_url.nunique() == manifest["videos"]
    pd.testing.assert_frame_equal(pool.iloc[:len(legacy)][legacy.columns].astype(str), legacy.astype(str))


def test_historical_classifier_export_cannot_overwrite_expanded_pool(tmp_path, monkeypatch):
    from src.pipelines import get_filtered_dataset
    output = tmp_path / "filtered_data.csv"
    output.write_text("existing expanded pool", encoding="utf-8")
    output.with_name("filtered_data_manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(get_filtered_dataset, "FILTERED_COMMENTS_PATH", output)
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        get_filtered_dataset.main()
    assert output.read_text(encoding="utf-8") == "existing expanded pool"
