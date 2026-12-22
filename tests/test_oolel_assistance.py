import csv
import threading
from types import SimpleNamespace

import pandas as pd
import pytest

from src.annotation.annotation_core import AnnotationService
from src.annotation.oolel_assistance import (
    CONSERVATIVE_PROMPT_V2,
    PROMPT_PROFILES,
    SUGGESTION_FIELDS,
    build_cleaned_suggestion_cache,
    clean_annotation_suggestion,
    generate_pending_suggestions,
    load_suggestion_cache,
    parse_oolel_output,
    annotation_history_video_counts,
    pool_video_report,
    select_new_candidates,
    text_sha256,
    validate_suggestion_for_comment,
)
from src.annotation.flask_oolel_batch_app import create_app
from src.annotation.oolel_batch_review import (
    OolelBatchReviewService,
    align_oolel_segments,
    align_oolel_to_input,
)


def test_parse_oolel_output_handles_expected_and_missing_wrapper():
    assert parse_oolel_output("<CORRECTION>  Ku gëm  </CORRECTION>") == "Ku gëm"
    assert parse_oolel_output("Ku   gëm") == "Ku gëm"
    assert parse_oolel_output("<CORRECTION>Ku gëm") == "Ku gëm"


def test_candidate_selection_excludes_reviewed_and_existing_rows():
    comments = pd.DataFrame(
        [
            {"source_index": 10, "clean_comment": "a", "video_url": "v1"},
            {"source_index": 11, "clean_comment": "b", "video_url": "v2"},
            {"source_index": 12, "clean_comment": "c", "video_url": "v3"},
            {"source_index": 13, "clean_comment": "d", "video_url": "v4"},
        ]
    )
    rows = select_new_candidates(
        comments,
        annotated_ids={10},
        existing_candidate_ids={11},
        limit=2,
    )
    assert [row["source_index"] for row in rows] == [12, 13]
    assert rows[0]["comment_sha256"] == text_sha256("c")


def _video_pool(sizes):
    rows, index = [], 0
    for video, size in sizes.items():
        for number in range(size):
            rows.append({"source_index": index, "clean_comment": f"{video} comment {number}",
                         "video_url": video})
            index += 1
    return pd.DataFrame(rows)


def _select(comments, limit, **kwargs):
    return select_new_candidates(comments, annotated_ids=set(), existing_candidate_ids=set(),
                                 limit=limit, **kwargs)


def test_selection_is_equal_across_videos_for_any_batch_size():
    comments = _video_pool({"a": 50, "b": 50, "c": 50, "d": 50, "e": 50})
    for limit in (60, 100, 101):
        counts = pd.Series([row["video_url"] for row in _select(comments, limit)]).value_counts()
        assert counts.max() - counts.min() <= 1
        assert len(counts) == 5


def test_selection_fills_underused_videos_first_using_history():
    comments = _video_pool({"old1": 50, "old2": 50, "new1": 50, "new2": 50})
    history = {"old1": 30, "old2": 30}
    picked = pd.Series([r["video_url"] for r in _select(comments, 60, video_history_counts=history)])
    counts = picked.value_counts()
    assert counts["new1"] == counts["new2"] == 30
    assert "old1" not in counts and "old2" not in counts
    second = pd.Series([r["video_url"] for r in _select(comments, 100, video_history_counts=history)]).value_counts()
    assert second["new1"] == second["new2"] == 40
    assert second["old1"] == second["old2"] == 10


def test_selection_spills_over_when_a_video_runs_out_and_respects_cap():
    comments = _video_pool({"small": 3, "big": 50})
    counts = pd.Series([r["video_url"] for r in _select(comments, 20)]).value_counts()
    assert counts["small"] == 3 and counts["big"] == 17
    capped = pd.Series([r["video_url"] for r in _select(comments, 20, per_video_cap=5)]).value_counts()
    assert capped["small"] == 3 and capped["big"] == 5


def test_selection_is_deterministic_seeded_and_not_the_first_rows():
    comments = _video_pool({"a": 100, "b": 100})
    first = [r["source_index"] for r in _select(comments, 20, seed=1)]
    assert first == [r["source_index"] for r in _select(comments, 20, seed=1)]
    assert first != [r["source_index"] for r in _select(comments, 20, seed=2)]
    assert sorted(first)[:10] != [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]


def test_history_video_counts_and_pool_report(tmp_path):
    root = tmp_path / "annotations"
    campaign = root / "campaigns" / "c1"
    campaign.mkdir(parents=True)
    pd.DataFrame([
        {"source_index": 1, "comment": "x", "video_url": "a", "status": "keep"},
        {"source_index": 1, "comment": "x", "video_url": "a", "status": "keep"},
        {"source_index": 2, "comment": "y", "video_url": "b", "status": "keep"},
    ]).to_csv(campaign / "gold_annotations.csv", index=False)
    pd.DataFrame([{"source_index": 3, "comment": "z", "video_url": "a"}]).to_csv(
        campaign / "oolel_candidates.csv", index=False)
    counts = annotation_history_video_counts([root])
    assert counts == {"a": 2, "b": 1}
    comments = _video_pool({"a": 4, "b": 4, "c": 4})
    report = pool_video_report(comments, campaign / "oolel_candidates.csv", annotated_ids=set(),
                               video_history_counts=counts)
    assert [row["video_url"] for row in report] == ["c", "b", "a"]
    # source_index 3 is already queued as a candidate, so video "a" has one fewer eligible row.
    assert {row["video_url"]: row["eligible"] for row in report} == {"a": 3, "b": 4, "c": 4}


def test_cache_rejects_comment_mismatch(tmp_path):
    path = tmp_path / "suggestions.csv"
    pd.DataFrame(
        [
            {
                "source_index": 7,
                "comment_sha256": text_sha256("original"),
                "suggestion": "correction",
                "status": "success",
            }
        ]
    ).to_csv(path, index=False)
    cached = load_suggestion_cache(path)
    assert validate_suggestion_for_comment(cached[7], "original") == "correction"
    with pytest.raises(ValueError, match="mismatch"):
        validate_suggestion_for_comment(cached[7], "another sentence")


def test_generation_is_incremental_and_resumable(tmp_path):
    candidates = tmp_path / "candidates.csv"
    suggestions = tmp_path / "suggestions.csv"
    pd.DataFrame(
        [
            {
                "source_index": 1,
                "comment": "kou dem",
                "video_url": "",
                "comment_sha256": text_sha256("kou dem"),
                "selected_utc": "now",
            },
            {
                "source_index": 2,
                "comment": "niom dem",
                "video_url": "",
                "comment_sha256": text_sha256("niom dem"),
                "selected_utc": "now",
            },
        ]
    ).to_csv(candidates, index=False)

    class FakeCorrector:
        model_id = "fake"
        revision = "fixed"
        max_new_tokens = 12
        system_prompt = "test prompt"

        def __init__(self):
            self.calls = []

        def correct(self, text):
            self.calls.append(text)
            return text.upper()

    first = FakeCorrector()
    summary = generate_pending_suggestions(candidates, suggestions, corrector=first)
    assert summary == {"pending": 2, "successes": 2, "failures": 0}
    assert first.calls == ["kou dem", "niom dem"]

    second = FakeCorrector()
    summary = generate_pending_suggestions(candidates, suggestions, corrector=second)
    assert summary == {"pending": 0, "successes": 0, "failures": 0}
    assert second.calls == []
    with suggestions.open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_conservative_prompt_encodes_annotation_guardrails():
    assert PROMPT_PROFILES["conservative_v2"] == CONSERVATIVE_PROMPT_V2
    for expected in ("named entities exactly", "French and English", "danga", "dina", "e to é"):
        assert expected in CONSERVATIVE_PROMPT_V2


def test_annotation_record_uses_frozen_oolel_sentence():
    service = AnnotationService.__new__(AnnotationService)
    service.comments = pd.DataFrame(
        [{"source_index": 3, "clean_comment": "kou dem", "video_url": "v"}]
    )
    service.lock = threading.RLock()
    service.latest_by_id = {}
    service.external_sentence_suggestions = {
        3: {
            "source_index": "3",
            "comment_sha256": text_sha256("kou dem"),
            "suggestion": "Ku dem",
            "status": "success",
            "model_id": "soynade-research/Oolel-Corrector",
            "requested_revision": "fixed-revision",
        }
    }
    service.analyze = lambda text: (
        text,
        [
            {
                "token": "kou",
                "changed": False,
                "review_required": False,
            }
        ],
    )
    record = service.record_at(0)
    assert record["auto_sentence"] == "Ku dem"
    assert record["suggestion_provider"] == "oolel_corrector"
    assert record["suggestion_provenance"]["revision"] == "fixed-revision"


def test_cleaned_oolel_cache_lowercases_and_removes_surface_punctuation(tmp_path):
    assert (
        clean_annotation_suggestion("Nanga Def? L'ENNEMI, foo-bar — waaw!")
        == "nanga def l'ennemi foo-bar waaw"
    )
    raw = tmp_path / "raw.csv"
    cleaned = tmp_path / "cleaned.csv"
    row = {field: "" for field in SUGGESTION_FIELDS}
    row.update(
        {
            "source_index": "4",
            "suggestion": "NANGA Def!",
            "status": "success",
        }
    )
    with raw.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUGGESTION_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    before = raw.read_text(encoding="utf-8")
    build_cleaned_suggestion_cache(raw, cleaned)
    assert raw.read_text(encoding="utf-8") == before
    with cleaned.open(encoding="utf-8", newline="") as handle:
        output = next(csv.DictReader(handle))
    assert output["suggestion"] == "nanga def"


class FakeBatchAnnotationService:
    def __init__(self):
        self.records = [
            {
                "position": position,
                "source_index": 100 + position,
                "comment": "DFAL ko!",
                "auto_sentence": "dfel ko",
                "token_rows": [
                    {"token": "DFAL", "changed": False, "review_required": False},
                    {"token": "ko", "changed": False, "review_required": False},
                ],
            }
            for position in range(12)
        ]
        self.annotated_ids = set()
        self.saved_payloads = []
        self.lookup_calls = []

    def base_token_suggestions(self, token):
        self.lookup_calls.append(token)
        candidate = SimpleNamespace(
            word="defal",
            as_dict=lambda: {
                "word": "defal",
                "score": 0.2,
                "pos": "VERB",
                "definition": "faire pour",
            },
        )
        return SimpleNamespace(
            candidates=(candidate,),
            french_candidate=None,
            french_score=None,
            reason="nearest Wolof form",
        )

    def record_at(self, position):
        return dict(self.records[int(position)])

    def next_unannotated_position(self, after=-1):
        for position in range(int(after) + 1, len(self.records)):
            if self.records[position]["source_index"] not in self.annotated_ids:
                return position
        return None

    def progress(self):
        saved = len(self.annotated_ids)
        return {"saved": saved, "campaign_saved": saved, "total": len(self.records)}

    def save(self, payload):
        self.saved_payloads.append(payload)
        self.annotated_ids.add(int(payload["source_index"]))
        return {}


def test_paired_wizard_uses_same_input_and_keeps_final_authoritative(tmp_path):
    base = FakeBatchAnnotationService()
    base.external_sentence_suggestions = {100: {"mono_sentence":"defal ko"}}
    service = OolelBatchReviewService(base, tmp_path/"memory.csv")
    record = service.next_batch(size=1)[0]
    first, second = record["replacement_units"]
    assert first["model_disagreement"] and first["mono_text"] == "defal"
    assert first["suggestions"].count("defal") == 1 and not second["model_disagreement"]
    service.save_batch([dict(position=0,source_index=100,status="keep",manual_sentence="def ko",
        corrections=[dict(unit_index=0,source_text="dfal",observed_oolel="dfel",correction="defal",
                          starting_candidate="defal",confirmation_source="monoise_candidate")])])
    assert base.saved_payloads[0]["manual_sentence"] == "def ko"
    assert base.saved_payloads[0]["paired_choices"][0]["starting_candidate"] == "defal"


def test_batch_service_limits_to_ten_and_reuses_confirmed_memory(tmp_path):
    base = FakeBatchAnnotationService()
    memory_path = tmp_path / "memory.csv"
    service = OolelBatchReviewService(base, memory_path)
    assert len(service.next_batch(size=10)) == 10

    service.save_batch(
        [
            {
                "position": 0,
                "source_index": 100,
                "status": "keep",
                "manual_sentence": "defal ko",
                "corrections": [
                    {
                        "unit_index": 0,
                        "observed_oolel": "dfel",
                        "source_text": "dfal",
                        "correction": "defal",
                        "confirmation_source": "manual",
                    }
                ],
            }
        ]
    )
    decorated = service.decorate_record(base.record_at(1))
    unit = decorated["replacement_units"][0]
    assert unit["oolel_text"] == "dfel"
    assert unit["source_text"] == "dfal"
    assert unit["memory_default"] == "defal"
    assert unit["auto_selected"] is True
    assert service.progress()["memory_confirmations"] == 1

    # A second valid contextual target makes the form ambiguous rather than
    # silently choosing the latest or most frequent value.
    service.save_batch(
        [
            {
                "position": 1,
                "source_index": 101,
                "status": "keep",
                "manual_sentence": "def ko",
                "corrections": [
                    {
                        "unit_index": 0,
                        "observed_oolel": "dfel",
                        "source_text": "dfal",
                        "correction": "def",
                        "confirmation_source": "manual",
                    }
                ],
            }
        ]
    )
    ambiguous = service.decorate_record(base.record_at(2))["replacement_units"][0]
    assert ambiguous["memory_default"] == ""
    assert ambiguous["auto_selected"] is False
    assert {row["correction"] for row in ambiguous["memory_options"]} == {
        "defal",
        "def",
    }


def test_batch_api_exposes_and_saves_records(tmp_path):
    service = OolelBatchReviewService(
        FakeBatchAnnotationService(), tmp_path / "memory.csv"
    )
    client = create_app(service).test_client()
    response = client.get("/api/batch?size=2")
    assert response.status_code == 200
    records = response.get_json()["records"]
    assert [row["source_index"] for row in records] == [100, 101]

    response = client.post(
        "/api/batch",
        json={
            "items": [
                {
                    "position": 0,
                    "source_index": 100,
                    "status": "keep",
                    "manual_sentence": "defal ko",
                    "corrections": [],
                }
            ]
        },
    )
    assert response.status_code == 200
    assert response.get_json()["saved"] == 1


def test_batch_rejects_changed_token_or_duplicate_record(tmp_path):
    service = OolelBatchReviewService(
        FakeBatchAnnotationService(), tmp_path / "memory.csv"
    )
    invalid = {
        "position": 0,
        "source_index": 100,
        "status": "keep",
        "manual_sentence": "defal ko",
        "corrections": [
            {
                "unit_index": 0,
                "observed_oolel": "changed",
                "source_text": "dfal",
                "correction": "defal",
            }
        ],
    }
    with pytest.raises(ValueError, match="Oolel replacement changed while the batch was open"):
        service.save_batch([invalid])
    valid = {**invalid, "corrections": []}
    with pytest.raises(ValueError, match="duplicate records"):
        service.save_batch([valid, valid])


def test_oolel_split_is_a_multiword_candidate_for_one_input_token(tmp_path):
    base = FakeBatchAnnotationService()
    base.records[0] = {
        "position": 0,
        "source_index": 100,
        "comment": "DINAMA!",
        "auto_sentence": "dina ma",
        "token_rows": [
            {"token": "DINAMA", "changed": False, "review_required": False}
        ],
    }
    service = OolelBatchReviewService(base, tmp_path / "memory.csv")
    record = service.decorate_record(base.record_at(0))
    assert record["input_sentence"] == "dinama"
    assert len(record["replacement_units"]) == 1
    unit = record["replacement_units"][0]
    assert unit["source_text"] == "dinama"
    assert unit["oolel_text"] == "dina ma"
    assert "dinama" in unit["suggestions"]
    assert base.lookup_calls[-1] == "dinama"


def test_oolel_alignment_keeps_neighboring_substitutions_separate():
    source = "non ma oumy dinama rayy néna ibnou ma diwalla café si bourou bi".split()
    target = "noon maa umi dina ma ray néna ibnu ma jël walla café ci buru bi"
    assert align_oolel_to_input(source, target) == [
        "noon",
        "maa",
        "umi",
        "dina ma",
        "ray",
        "néna",
        "ibnu",
        "ma",
        "jël walla",
        "café",
        "ci",
        "buru",
        "bi",
    ]
    segments = align_oolel_segments(source, target)
    split = next(segment for segment in segments if segment["source_text"] == "dinama")
    assert split["oolel_text"] == "dina ma"
    assert split["source_count"] == 1
    assert split["target_count"] == 2
