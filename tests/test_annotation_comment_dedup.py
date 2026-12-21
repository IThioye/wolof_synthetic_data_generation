import csv

import pandas as pd

from src.annotation.oolel_assistance import (
    annotation_history_keys,
    append_candidate_batch,
    comment_dedup_key,
)


def test_key_ignores_formatting_but_not_orthographic_variants():
    assert comment_dedup_key(" JËRËJËF!!\u200b ") == comment_dedup_key("jërëjëf")
    assert comment_dedup_key("l’homme") == comment_dedup_key("L'HOMME")
    assert comment_dedup_key("jërëjëf") != comment_dedup_key("jerejef")
    assert comment_dedup_key("da ma") != comment_dedup_key("dama")
    assert comment_dedup_key("ok 👍") != comment_dedup_key("ok 👎")


def test_batch_blocks_discarded_and_queued_comments_under_other_ids(tmp_path):
    history = tmp_path / "campaigns" / "old" / "gold_annotations.csv"
    history.parent.mkdir(parents=True)
    with history.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_index", "comment", "status"])
        writer.writerow([1, "Jërëjëf !", "discard_uninteresting"])
    ids, keys = annotation_history_keys([tmp_path])
    assert ids == {1}
    pool = pd.DataFrame([
        (11, "jërëjëf", "video-b"),
        (12, "Dama dem", "video-a"),
        (13, "dama dem!!!", "video-b"),
        (14, "Da ma dem", "video-a"),
        (15, "da ma dem", "video-b"),
    ], columns=["source_index", "clean_comment", "video_url"])
    path = tmp_path / "campaigns" / "new" / "oolel_candidates.csv"
    first = append_candidate_batch(path, pool, annotated_ids=ids, excluded_comment_keys=keys, limit=1)
    second = append_candidate_batch(path, pool, annotated_ids=ids, excluded_comment_keys=keys, limit=5)
    assert [r["source_index"] for r in first] == [12]
    assert [r["source_index"] for r in second] == [14]
