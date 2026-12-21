"""Leakage-safe lexical audit for a possible TNT Hybrid V4.

The audit deliberately uses only the locked Gold-train file.  It projects the
same deterministic character Levenshtein alignment used by TNT onto
whitespace-delimited word spans, keeps only bidirectionally stable 1-to-1 word
blocks for the lexical memory, and estimates held-out coverage with
leave-one-video-out folds.

Gold-dev and Gold-test are never loaded by this module.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Iterable, Mapping, Sequence

import pandas as pd

from src.config import GOLD_TRAIN_PATH, M7_RESULTS_DIR
from src.modeling.benchmark_data import load_gold_split
from src.modeling.gate_alignment import _levenshtein_operations


EXPERIMENT_NAME = "tnt_hybrid_v4_lexical_audit_v1"
RESULTS_DIR = M7_RESULTS_DIR / EXPERIMENT_NAME
WORD_PATTERN = re.compile(
    r"(?:__protected_\d+__|[^\W_]+(?:['\N{RIGHT SINGLE QUOTATION MARK}\N{MODIFIER LETTER APOSTROPHE}-][^\W_]+)*)\Z",
    flags=re.UNICODE,
)


@dataclass(frozen=True)
class TokenSpan:
    index: int
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class AlignmentBlock:
    source_indices: tuple[int, ...]
    target_indices: tuple[int, ...]
    source_text: str
    target_text: str
    arity: str
    bidirectionally_stable: bool
    lexical_1to1: bool
    spacing_only: bool
    operation_type: str
    source_key: str
    target_key: str
    exclusion_reason: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_text(value: object) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def _lexical_key(value: object) -> str:
    return unicodedata.normalize("NFC", str(value)).casefold()


def _tokenize_whitespace(text: str) -> list[TokenSpan]:
    return [
        TokenSpan(index=index, text=match.group(), start=match.start(), end=match.end())
        for index, match in enumerate(re.finditer(r"\S+", text, flags=re.UNICODE))
    ]


def _char_to_token(text: str, tokens: Sequence[TokenSpan]) -> list[int]:
    mapping = [-1] * len(text)
    for token in tokens:
        mapping[token.start : token.end] = [token.index] * (token.end - token.start)
    return mapping


def _token_relations(
    source: str,
    target: str,
    source_tokens: Sequence[TokenSpan],
    target_tokens: Sequence[TokenSpan],
) -> set[tuple[int, int]]:
    source_map = _char_to_token(source, source_tokens)
    target_map = _char_to_token(target, target_tokens)
    relations: set[tuple[int, int]] = set()
    for move, source_index, target_index in _levenshtein_operations(source, target):
        if move not in {"match", "substitute"}:
            continue
        assert source_index is not None and target_index is not None
        source_token = source_map[source_index]
        target_token = target_map[target_index]
        if source_token >= 0 and target_token >= 0:
            relations.add((source_token, target_token))
    return relations


def _connected_components(
    source_count: int,
    target_count: int,
    relations: set[tuple[int, int]],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    adjacency: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    for source_index, target_index in relations:
        source_node = ("s", source_index)
        target_node = ("t", target_index)
        adjacency[source_node].add(target_node)
        adjacency[target_node].add(source_node)
    for source_index in range(source_count):
        adjacency[("s", source_index)]
    for target_index in range(target_count):
        adjacency[("t", target_index)]

    components: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    visited: set[tuple[str, int]] = set()
    for node in sorted(adjacency):
        if node in visited:
            continue
        queue = deque([node])
        visited.add(node)
        source_indices: set[int] = set()
        target_indices: set[int] = set()
        while queue:
            side, index = queue.popleft()
            (source_indices if side == "s" else target_indices).add(index)
            for neighbor in adjacency[(side, index)]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        components.append((tuple(sorted(source_indices)), tuple(sorted(target_indices))))

    def sort_key(component):
        sources, targets = component
        source_position = sources[0] if sources else math.inf
        target_position = targets[0] if targets else math.inf
        return min(source_position, target_position), source_position, target_position

    return sorted(components, key=sort_key)


def _span_text(text: str, tokens: Sequence[TokenSpan], indices: Sequence[int]) -> str:
    if not indices:
        return ""
    return text[tokens[indices[0]].start : tokens[indices[-1]].end]


def _without_combining_marks(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold())
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def _operation_type(source: str, target: str) -> str:
    if source == target:
        return "identity"
    if _lexical_key(source) == _lexical_key(target):
        return "case_only"
    if _without_combining_marks(source) == _without_combining_marks(target):
        return "diacritic_only"
    edits = {
        move
        for move, _, _ in _levenshtein_operations(source, target)
        if move != "match"
    }
    if len(edits) == 1:
        return next(iter(edits))
    return "mixed"


def align_lexical_blocks(source: str, target: str) -> list[AlignmentBlock]:
    """Project TNT's character alignment onto conservative lexical blocks."""
    source = _canonical_text(source)
    target = _canonical_text(target)
    source_tokens = _tokenize_whitespace(source)
    target_tokens = _tokenize_whitespace(target)
    forward = _token_relations(source, target, source_tokens, target_tokens)
    reverse_raw = _token_relations(target, source, target_tokens, source_tokens)
    reverse = {(source_index, target_index) for target_index, source_index in reverse_raw}

    forward_source_neighbors: dict[int, set[int]] = defaultdict(set)
    forward_target_neighbors: dict[int, set[int]] = defaultdict(set)
    reverse_source_neighbors: dict[int, set[int]] = defaultdict(set)
    reverse_target_neighbors: dict[int, set[int]] = defaultdict(set)
    for source_index, target_index in forward:
        forward_source_neighbors[source_index].add(target_index)
        forward_target_neighbors[target_index].add(source_index)
    for source_index, target_index in reverse:
        reverse_source_neighbors[source_index].add(target_index)
        reverse_target_neighbors[target_index].add(source_index)

    blocks: list[AlignmentBlock] = []
    for source_indices, target_indices in _connected_components(
        len(source_tokens), len(target_tokens), forward
    ):
        source_text = _span_text(source, source_tokens, source_indices)
        target_text = _span_text(target, target_tokens, target_indices)
        arity = f"{len(source_indices)}to{len(target_indices)}"
        stable = all(
            forward_source_neighbors[index] == reverse_source_neighbors[index]
            for index in source_indices
        ) and all(
            forward_target_neighbors[index] == reverse_target_neighbors[index]
            for index in target_indices
        )
        source_is_word = bool(
            len(source_indices) == 1 and WORD_PATTERN.fullmatch(source_text)
        )
        target_is_word = bool(
            len(target_indices) == 1 and WORD_PATTERN.fullmatch(target_text)
        )
        lexical_1to1 = bool(
            len(source_indices) == 1
            and len(target_indices) == 1
            and stable
            and source_is_word
            and target_is_word
        )
        if not source_indices:
            exclusion = "target_only_insertion"
        elif not target_indices:
            exclusion = "source_only_deletion"
        elif not stable:
            exclusion = "directionally_ambiguous"
        elif len(source_indices) != 1 or len(target_indices) != 1:
            exclusion = "non_1to1"
        elif not source_is_word or not target_is_word:
            exclusion = "punctuation_or_nonlexical"
        else:
            exclusion = ""
        source_joined = "".join(source_tokens[index].text for index in source_indices)
        target_joined = "".join(target_tokens[index].text for index in target_indices)
        spacing_only = bool(
            source_indices
            and target_indices
            and _lexical_key(source_joined) == _lexical_key(target_joined)
            and (len(source_indices) != 1 or len(target_indices) != 1)
        )
        operation = (
            _operation_type(source_text, target_text)
            if len(source_indices) == 1 and len(target_indices) == 1
            else "spacing_only" if spacing_only else "block_change"
        )
        blocks.append(
            AlignmentBlock(
                source_indices=source_indices,
                target_indices=target_indices,
                source_text=source_text,
                target_text=target_text,
                arity=arity,
                bidirectionally_stable=stable,
                lexical_1to1=lexical_1to1,
                spacing_only=spacing_only,
                operation_type=operation,
                source_key=_lexical_key(source_text) if source_text else "",
                target_key=_lexical_key(target_text) if target_text else "",
                exclusion_reason=exclusion,
            )
        )
    return blocks


def align_frame(frame: pd.DataFrame, split_label: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in frame.to_dict("records"):
        for block_index, block in enumerate(
            align_lexical_blocks(record["source_text"], record["target_text"])
        ):
            source_id = str(record["source_id"])
            source_index = record.get("source_index", "")
            if source_index == "" and source_id.startswith("gold:"):
                source_index = source_id.rsplit(":", 1)[-1]
            rows.append(
                {
                    "split_label": split_label,
                    "source_id": source_id,
                    "source_index": source_index,
                    "video_url": record.get("video_url", ""),
                    "block_index": block_index,
                    **asdict(block),
                }
            )
    return pd.DataFrame(rows)


def build_lexicon(blocks: pd.DataFrame) -> pd.DataFrame:
    accepted = blocks.loc[blocks["lexical_1to1"]].copy()
    if accepted.empty:
        return pd.DataFrame(
            columns=[
                "source_key",
                "candidate_key",
                "source_surface",
                "candidate_surface",
                "count",
                "distinct_rows",
                "distinct_videos",
                "probability",
                "operation_type",
                "is_keep",
            ]
        )

    rows: list[dict[str, object]] = []
    source_totals = accepted.groupby("source_key").size().to_dict()
    for (source_key, target_key), group in accepted.groupby(
        ["source_key", "target_key"], sort=True
    ):
        source_surface = Counter(group["source_text"]).most_common(1)[0][0]
        candidate_surface = Counter(group["target_text"]).most_common(1)[0][0]
        operation = Counter(group["operation_type"]).most_common(1)[0][0]
        count = len(group)
        rows.append(
            {
                "source_key": source_key,
                "candidate_key": target_key,
                "source_surface": source_surface,
                "candidate_surface": candidate_surface,
                "count": count,
                "distinct_rows": int(group["source_id"].nunique()),
                "distinct_videos": int(group["video_url"].nunique()),
                "probability": count / int(source_totals[source_key]),
                "operation_type": operation,
                "is_keep": source_key == target_key,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["source_key", "probability", "count", "candidate_key"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)


def _candidate_lookup(lexicon: pd.DataFrame) -> dict[str, list[dict[str, object]]]:
    lookup: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in lexicon.to_dict("records"):
        lookup[str(row["source_key"])].append(row)
    return dict(lookup)


def evaluate_lexicon(
    validation_blocks: pd.DataFrame,
    lexicon: pd.DataFrame,
    held_out_video: str,
) -> pd.DataFrame:
    lookup = _candidate_lookup(lexicon)
    rows: list[dict[str, object]] = []
    for block in validation_blocks.loc[validation_blocks["lexical_1to1"]].to_dict(
        "records"
    ):
        candidates = lookup.get(str(block["source_key"]), [])
        candidate_keys = [str(candidate["candidate_key"]) for candidate in candidates]
        candidate_probabilities = [
            float(candidate["probability"]) for candidate in candidates
        ]
        known = bool(candidates)
        changed = block["source_key"] != block["target_key"]
        target_present = block["target_key"] in candidate_keys
        keep_observed = block["source_key"] in candidate_keys
        top_candidate = candidate_keys[0] if candidate_keys else ""
        rows.append(
            {
                "held_out_video": held_out_video,
                "source_id": block["source_id"],
                "source_index": block["source_index"],
                "source_surface": block["source_text"],
                "gold_surface": block["target_text"],
                "source_key": block["source_key"],
                "gold_key": block["target_key"],
                "gold_change": changed,
                "known_surface": known,
                "candidate_count": len(candidate_keys),
                "candidate_keys": json.dumps(candidate_keys, ensure_ascii=False),
                "candidate_probabilities": json.dumps(
                    candidate_probabilities, ensure_ascii=False
                ),
                "keep_observed_in_training": keep_observed,
                "gold_in_observed_candidates": target_present,
                "gold_available_with_architectural_keep": (
                    not changed or target_present
                ),
                "top_candidate_key": top_candidate,
                "top_candidate_correct": top_candidate == block["target_key"],
                "oov": not known,
                "operation_type": block["operation_type"],
            }
        )
    return pd.DataFrame(rows)


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _lexicon_stats(lexicon: pd.DataFrame) -> dict[str, object]:
    if lexicon.empty:
        return {
            "surfaces": 0,
            "candidate_entries": 0,
            "keep_entries": 0,
            "correction_entries": 0,
            "ambiguous_surfaces": 0,
            "keep_and_change_surfaces": 0,
            "repeated_correction_entries": 0,
            "correction_occurrences": 0,
            "repeated_correction_occurrences": 0,
            "repeated_correction_occurrence_share": None,
        }
    per_surface = lexicon.groupby("source_key")
    candidate_counts = per_surface.size()
    keep_and_change = per_surface["is_keep"].agg(lambda values: values.any() and (~values).any())
    correction_entries = lexicon.loc[~lexicon["is_keep"]]
    correction_occurrences = int(correction_entries["count"].sum())
    repeated_occurrences = int(
        correction_entries.loc[correction_entries["distinct_rows"] >= 2, "count"].sum()
    )
    return {
        "surfaces": int(lexicon["source_key"].nunique()),
        "candidate_entries": int(len(lexicon)),
        "keep_entries": int(lexicon["is_keep"].sum()),
        "correction_entries": int((~lexicon["is_keep"]).sum()),
        "ambiguous_surfaces": int((candidate_counts > 1).sum()),
        "keep_and_change_surfaces": int(keep_and_change.sum()),
        "repeated_correction_entries": int(
            ((~lexicon["is_keep"]) & (lexicon["distinct_rows"] >= 2)).sum()
        ),
        "correction_occurrences": correction_occurrences,
        "repeated_correction_occurrences": repeated_occurrences,
        "repeated_correction_occurrence_share": _safe_rate(
            repeated_occurrences, correction_occurrences
        ),
    }


def _evaluation_stats(evaluation: pd.DataFrame) -> dict[str, object]:
    total = len(evaluation)
    changed = evaluation.loc[evaluation["gold_change"]]
    kept = evaluation.loc[~evaluation["gold_change"]]
    known = int(evaluation["known_surface"].sum()) if total else 0
    changed_known = int(changed["known_surface"].sum()) if len(changed) else 0
    oracle = (
        int(changed["gold_in_observed_candidates"].sum()) if len(changed) else 0
    )
    top_correct = int(changed["top_candidate_correct"].sum()) if len(changed) else 0
    oov_kept = int((kept["oov"]).sum()) if len(kept) else 0
    return {
        "eligible_1to1_words": total,
        "gold_keep_words": int(len(kept)),
        "gold_change_words": int(len(changed)),
        "known_surface_words": known,
        "surface_coverage": _safe_rate(known, total),
        "known_changed_surfaces": changed_known,
        "changed_surface_coverage": _safe_rate(changed_known, len(changed)),
        "oracle_correct_candidates": oracle,
        "oracle_candidate_recall": _safe_rate(oracle, len(changed)),
        "top1_corrected_words": top_correct,
        "top1_correction_accuracy": _safe_rate(top_correct, len(changed)),
        "oov_words": int(evaluation["oov"].sum()) if total else 0,
        "oov_gold_keep_words": oov_kept,
        "oov_gold_change_words": int((changed["oov"]).sum()) if len(changed) else 0,
        "oov_keep_share": _safe_rate(oov_kept, int(evaluation["oov"].sum()))
        if total
        else None,
    }


def _alignment_stats(blocks: pd.DataFrame) -> dict[str, object]:
    arity = blocks["arity"].value_counts().sort_index().to_dict()
    exclusions = (
        blocks.loc[~blocks["lexical_1to1"], "exclusion_reason"]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    return {
        "blocks": int(len(blocks)),
        "arity_counts": {str(key): int(value) for key, value in arity.items()},
        "bidirectionally_stable_blocks": int(
            blocks["bidirectionally_stable"].sum()
        ),
        "accepted_lexical_1to1_blocks": int(blocks["lexical_1to1"].sum()),
        "spacing_only_blocks": int(blocks["spacing_only"].sum()),
        "accepted_operation_counts": {
            str(key): int(value)
            for key, value in blocks.loc[
                blocks["lexical_1to1"], "operation_type"
            ].value_counts().sort_index().items()
        },
        "exclusion_counts": {
            str(key): int(value) for key, value in exclusions.items()
        },
    }


def _annotation_consistency(raw_gold: pd.DataFrame, blocks: pd.DataFrame) -> dict[str, object]:
    source_exact = target_exact = parsed = 0
    comparable = agreeing = 0
    block_lookup = {
        (str(row.source_id), tuple(row.source_indices)): row
        for row in blocks.itertuples()
        if row.lexical_1to1
    }
    for row in raw_gold.itertuples():
        try:
            annotations = json.loads(row.token_corrections_json)
        except (TypeError, json.JSONDecodeError):
            continue
        parsed += 1
        reconstructed_source = _canonical_text(
            " ".join(str(value.get("token", "")) for value in annotations)
        )
        reconstructed_target = _canonical_text(
            " ".join(str(value.get("final_correction", "")) for value in annotations)
        )
        source_matches = reconstructed_source == _canonical_text(row.comment)
        target_matches = reconstructed_target == _canonical_text(row.manual_formal_wolof)
        source_exact += int(source_matches)
        target_exact += int(target_matches)
        if not source_matches:
            continue
        source_id = f"gold:train:{row.source_index}"
        for index, annotation in enumerate(annotations):
            final_correction = _canonical_text(annotation.get("final_correction", ""))
            if len(_tokenize_whitespace(final_correction)) != 1:
                continue
            aligned = block_lookup.get((source_id, (index,)))
            if aligned is None:
                continue
            comparable += 1
            agreeing += int(
                _lexical_key(aligned.target_text) == _lexical_key(final_correction)
            )
    return {
        "rows": int(len(raw_gold)),
        "parsed_annotation_rows": parsed,
        "source_reconstruction_exact_rows": source_exact,
        "target_reconstruction_exact_rows": target_exact,
        "comparable_1to1_occurrences": comparable,
        "aligner_annotation_agreements": agreeing,
        "aligner_annotation_agreement_rate": _safe_rate(agreeing, comparable),
    }


def _markdown_report(summary: Mapping[str, object]) -> str:
    overall = summary["leave_one_video_out_micro"]
    lexicon = summary["full_gold_train_lexicon"]
    alignment = summary["full_gold_train_alignment"]
    consistency = summary["token_annotation_consistency"]
    oracle = overall.get("oracle_candidate_recall")
    coverage = overall.get("changed_surface_coverage")

    def examples_table(records, columns):
        if not records:
            return "No examples."
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join("---" for _ in columns) + " |"
        body = []
        for record in records:
            values = [str(record.get(column, "")).replace("|", "\\|") for column in columns]
            body.append("| " + " | ".join(values) + " |")
        return "\n".join([header, separator, *body])

    def percentage(value):
        return "n/a" if value is None else f"{100 * float(value):.1f}%"

    if oracle is None:
        conclusion = "The audit contains no eligible changed words."
    elif oracle >= 0.50:
        conclusion = (
            "The lexical route has a strong enough cross-video oracle ceiling to justify "
            "a contextual candidate-ranking prototype."
        )
    elif oracle >= 0.30:
        conclusion = (
            "The lexical route has useful but partial coverage. A minimal lexical feature "
            "and candidate-ranking experiment is justified, while TNT fallback remains essential."
        )
    else:
        conclusion = (
            "Gold-train lexical recurrence is too low to justify the full V4 ranker on its "
            "own. Candidate expansion or more annotated data should come first."
        )

    return f"""# TNT Hybrid V4 lexical audit

## Scope

- Source: locked Gold-train only ({summary['gold_train_rows']} rows, {summary['gold_train_videos']} videos).
- Gold-dev loaded: no.
- Gold-test loaded: no.
- Coverage estimate: leave-one-video-out; every evaluated occurrence is absent from the lexicon-building fold.
- Lexical memory: only bidirectionally stable 1-to-1 word blocks.

## Main findings

- Accepted lexical 1-to-1 blocks in full Gold-train: {alignment['accepted_lexical_1to1_blocks']}.
- Spacing-only multiword blocks: {alignment['spacing_only_blocks']}.
- Full-train lexical surfaces: {lexicon['surfaces']}.
- Correction candidate entries: {lexicon['correction_entries']}.
- Correction entries repeated in at least two distinct rows: {lexicon['repeated_correction_entries']}.
- Changed-word occurrences backed by a mapping repeated in another row: {lexicon['repeated_correction_occurrences']} / {lexicon['correction_occurrences']} ({percentage(lexicon.get('repeated_correction_occurrence_share'))}).
- Surfaces observed as both KEEP and correction: {lexicon['keep_and_change_surfaces']}.
- Cross-video changed-surface coverage: {percentage(coverage)}.
- Cross-video oracle candidate recall: {percentage(oracle)}.
- Cross-video dominant-candidate accuracy on changed words: {percentage(overall.get('top1_correction_accuracy'))}.
- OOV words that are Gold KEEP: {overall['oov_gold_keep_words']} / {overall['oov_words']} ({percentage(overall.get('oov_keep_share'))}).
- Token annotation target reconstruction: {consistency['target_reconstruction_exact_rows']} / {consistency['rows']} rows.
- Strict aligner agreement with comparable reviewed token mappings: {consistency['aligner_annotation_agreements']} / {consistency['comparable_1to1_occurrences']} ({percentage(consistency.get('aligner_annotation_agreement_rate'))}).

## Interpretation

{conclusion}

The oracle result is a ceiling for the Gold-only lexical memory, not an expected model score. It says only how often the correct changed form was available among candidates built from other videos. It does not measure whether a contextual ranker can select that form.

## Most repeated correction mappings

{examples_table(summary['examples']['top_repeated_corrections'], ['source_surface', 'candidate_surface', 'count', 'distinct_videos', 'probability'])}

## Surfaces observed as both KEEP and correction

{examples_table(summary['examples']['keep_and_change_candidates'], ['source_surface', 'candidate_surface', 'count', 'probability', 'is_keep'])}

## Example changed OOV occurrences

{examples_table(summary['examples']['changed_oov'], ['source_surface', 'gold_surface', 'held_out_video'])}

## Generated artifacts

- `audit_summary.json`: complete counts, fold metrics, and leakage policy.
- `full_gold_train_alignment_blocks.csv`: every aligned block, including rejected cases.
- `full_gold_train_lexicon.csv`: accepted candidate memory built for descriptive analysis.
- `leave_one_video_out_occurrences.csv`: out-of-fold word-level coverage decisions.
- `leave_one_video_out_folds.csv`: fold summaries.
"""


def run_lexical_audit(output_dir: Path | str = RESULTS_DIR) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gold = load_gold_split(GOLD_TRAIN_PATH, "train")
    # Read the same file only for the annotation-consistency audit.  No other
    # Gold split is accessed.
    raw_gold = pd.read_csv(GOLD_TRAIN_PATH, keep_default_na=False)
    full_blocks = align_frame(gold, "gold_train_full")
    full_lexicon = build_lexicon(full_blocks)

    fold_evaluations: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, object]] = []
    videos = sorted(value for value in gold["video_url"].unique() if str(value))
    if len(videos) < 2:
        raise ValueError("A leave-one-video-out audit requires at least two videos")
    for held_out_video in videos:
        training = gold.loc[~gold["video_url"].eq(held_out_video)].reset_index(drop=True)
        validation = gold.loc[gold["video_url"].eq(held_out_video)].reset_index(drop=True)
        if set(training["source_id"]) & set(validation["source_id"]):
            raise RuntimeError("Source ID leakage across lexical audit fold")
        training_blocks = align_frame(training, f"train_without:{held_out_video}")
        validation_blocks = align_frame(validation, f"held_out:{held_out_video}")
        lexicon = build_lexicon(training_blocks)
        evaluation = evaluate_lexicon(validation_blocks, lexicon, held_out_video)
        fold_evaluations.append(evaluation)
        fold_summaries.append(
            {
                "held_out_video": held_out_video,
                "training_rows": int(len(training)),
                "validation_rows": int(len(validation)),
                **{f"lexicon_{key}": value for key, value in _lexicon_stats(lexicon).items()},
                **_evaluation_stats(evaluation),
            }
        )

    all_evaluations = pd.concat(fold_evaluations, ignore_index=True)
    fold_frame = pd.DataFrame(fold_summaries)
    corrections = full_lexicon.loc[~full_lexicon["is_keep"]].sort_values(
        ["distinct_rows", "count", "source_key", "candidate_key"],
        ascending=[False, False, True, True],
    )
    ambiguous = full_lexicon.groupby("source_key").filter(
        lambda group: group["is_keep"].any() and (~group["is_keep"]).any()
    )
    changed_oov = all_evaluations.loc[
        all_evaluations["gold_change"] & all_evaluations["oov"]
    ]

    def records(frame: pd.DataFrame, columns: Sequence[str], limit: int) -> list[dict]:
        selected = frame.loc[:, list(columns)].head(limit)
        output: list[dict] = []
        for raw in selected.to_dict("records"):
            cleaned = {}
            for key, value in raw.items():
                if pd.isna(value):
                    cleaned[key] = None
                elif hasattr(value, "item"):
                    cleaned[key] = value.item()
                else:
                    cleaned[key] = value
            output.append(cleaned)
        return output

    summary: dict[str, object] = {
        "created_at_utc": _utc_now(),
        "experiment": EXPERIMENT_NAME,
        "purpose": "Gold-train-only feasibility audit for lexical contextual routing",
        "gold_train_source": str(GOLD_TRAIN_PATH.resolve()),
        "gold_train_sha256": _sha256_file(GOLD_TRAIN_PATH),
        "gold_train_rows": int(len(gold)),
        "gold_train_videos": int(gold["video_url"].nunique()),
        "gold_dev_loaded": False,
        "gold_test_loaded": False,
        "alignment_policy": (
            "TNT character Levenshtein projected to whitespace word spans; "
            "lexicon accepts only bidirectionally stable lexical 1-to-1 blocks"
        ),
        "validation_policy": "leave-one-video-out within locked Gold-train",
        "full_gold_train_alignment": _alignment_stats(full_blocks),
        "full_gold_train_lexicon": _lexicon_stats(full_lexicon),
        "token_annotation_consistency": _annotation_consistency(raw_gold, full_blocks),
        "leave_one_video_out_micro": _evaluation_stats(all_evaluations),
        "leave_one_video_out_folds": fold_summaries,
        "examples": {
            "top_repeated_corrections": records(
                corrections,
                [
                    "source_surface",
                    "candidate_surface",
                    "count",
                    "distinct_rows",
                    "distinct_videos",
                    "probability",
                    "operation_type",
                ],
                20,
            ),
            "keep_and_change_candidates": records(
                ambiguous,
                [
                    "source_surface",
                    "candidate_surface",
                    "count",
                    "probability",
                    "is_keep",
                ],
                30,
            ),
            "changed_oov": records(
                changed_oov,
                ["source_surface", "gold_surface", "held_out_video"],
                20,
            ),
        },
    }

    full_blocks.to_csv(
        output_dir / "full_gold_train_alignment_blocks.csv",
        index=False,
        encoding="utf-8",
    )
    full_lexicon.to_csv(
        output_dir / "full_gold_train_lexicon.csv", index=False, encoding="utf-8"
    )
    all_evaluations.to_csv(
        output_dir / "leave_one_video_out_occurrences.csv",
        index=False,
        encoding="utf-8",
    )
    fold_frame.to_csv(
        output_dir / "leave_one_video_out_folds.csv", index=False, encoding="utf-8"
    )
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "lexical_audit_report.md").write_text(
        _markdown_report(summary), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_lexical_audit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
