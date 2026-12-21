"""Twenty-sentence Oolel review workflow with reusable token correction memory."""

from __future__ import annotations

import csv
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from rapidfuzz.distance import Levenshtein

from .annotation_core import (
    AnnotationService,
    VALID_STATUSES,
    surface_word_tokens,
)
from .oolel_assistance import clean_annotation_suggestion


MEMORY_FIELDS = (
    "saved_utc",
    "source_index",
    "token_index",
    "observed_token",
    "corrected_text",
    "sentence_context",
    "confirmation_source",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _alignment_steps(
    source_tokens: list[str],
    target_sentence: str,
) -> tuple[list[str], list[tuple[int, int, int, int]]]:
    source = [str(token) for token in source_tokens]
    target = surface_word_tokens(target_sentence)
    rows, columns = len(source), len(target)
    infinity = float("inf")
    costs = [[infinity] * (columns + 1) for _ in range(rows + 1)]
    back: list[list[tuple[int, int, int, int] | None]] = [
        [None] * (columns + 1) for _ in range(rows + 1)
    ]
    costs[0][0] = 0.0

    def update(
        source_index: int,
        target_index: int,
        source_take: int,
        target_take: int,
        operation_cost: float,
    ) -> None:
        next_source = source_index + source_take
        next_target = target_index + target_take
        candidate = costs[source_index][target_index] + operation_cost
        # Strict comparison preserves the declared transition order for ties.
        if candidate + 1e-12 < costs[next_source][next_target]:
            costs[next_source][next_target] = candidate
            back[next_source][next_target] = (
                source_index,
                target_index,
                source_take,
                target_take,
            )

    for source_index in range(rows + 1):
        for target_index in range(columns + 1):
            if costs[source_index][target_index] == infinity:
                continue
            for source_take, target_take in ((1, 1), (1, 2), (2, 1)):
                if (
                    source_index + source_take > rows
                    or target_index + target_take > columns
                ):
                    continue
                source_joined = "".join(
                    source[source_index : source_index + source_take]
                ).casefold()
                target_joined = "".join(
                    target[target_index : target_index + target_take]
                ).casefold()
                lexical_cost = float(
                    Levenshtein.normalized_distance(source_joined, target_joined)
                )
                boundary_cost = 0.10 * (source_take + target_take - 2)
                update(
                    source_index,
                    target_index,
                    source_take,
                    target_take,
                    lexical_cost + boundary_cost,
                )
            if source_index < rows:
                update(source_index, target_index, 1, 0, 0.95)
            if target_index < columns:
                update(source_index, target_index, 0, 1, 0.95)

    if rows and back[rows][columns] is None:
        raise ValueError("Could not align Oolel output to the input sentence")

    steps = []
    source_index, target_index = rows, columns
    while source_index or target_index:
        step = back[source_index][target_index]
        if step is None:
            raise ValueError("Incomplete Oolel/input alignment")
        previous_source, previous_target, source_take, target_take = step
        steps.append(
            (
                previous_source,
                previous_target,
                source_take,
                target_take,
            )
        )
        source_index, target_index = previous_source, previous_target
    steps.reverse()

    return target, steps


def align_oolel_segments(
    source_tokens: list[str],
    target_sentence: str,
) -> list[dict]:
    """Return monotonic input/Oolel replacement units.

    A single unit can represent 1→1, 1→2, 2→1, an Oolel insertion, or an
    Oolel deletion. The UI therefore selects what Oolel produced while lookup
    candidates are generated from the aligned input span.
    """
    source = [str(token) for token in source_tokens]
    target, steps = _alignment_steps(source, target_sentence)
    segments = []
    for unit_index, (
        source_index,
        target_index,
        source_take,
        target_take,
    ) in enumerate(steps):
        segments.append(
            {
                "unit_index": unit_index,
                "source_start": source_index,
                "source_end": source_index + source_take,
                "target_start": target_index,
                "target_end": target_index + target_take,
                "source_text": " ".join(
                    source[source_index : source_index + source_take]
                ),
                "oolel_text": " ".join(
                    target[target_index : target_index + target_take]
                ),
                "source_count": source_take,
                "target_count": target_take,
            }
        )
    return segments


def align_oolel_to_input(
    source_tokens: list[str],
    target_sentence: str,
) -> list[str]:
    """Compatibility view with one aligned candidate slot per input word."""
    aligned = [""] * len(source_tokens)
    leading_insertions: list[str] = []
    for segment in align_oolel_segments(source_tokens, target_sentence):
        source_start = segment["source_start"]
        source_count = segment["source_count"]
        target_count = segment["target_count"]
        target_phrase = segment["oolel_text"]
        if source_count == 1:
            aligned[source_start] = target_phrase
        elif source_count == 2:
            aligned[source_start] = target_phrase
            aligned[source_start + 1] = ""
        elif target_count:
            if source_start:
                aligned[source_start - 1] = " ".join(
                    part for part in (aligned[source_start - 1], target_phrase) if part
                )
            else:
                leading_insertions.append(target_phrase)
    if leading_insertions and aligned:
        aligned[0] = " ".join((*leading_insertions, aligned[0])).strip()
    return aligned


class OolelBatchReviewService:
    def __init__(
        self,
        annotation_service: AnnotationService,
        memory_path: str | Path,
    ):
        self.annotation_service = annotation_service
        self.memory_path = Path(memory_path)
        self.lock = threading.RLock()
        self.memory = self._load_memory()

    def _load_memory(self) -> defaultdict[str, Counter[str]]:
        memory: dict[str, Counter[str]] = defaultdict(Counter)
        if not self.memory_path.is_file():
            return memory
        with self.memory_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                observed = str(row.get("observed_token", "")).strip().casefold()
                corrected = str(row.get("corrected_text", "")).strip()
                if observed and corrected:
                    memory[observed][corrected] += 1
        return memory

    def _memory_options(self, token: str) -> list[dict]:
        counts = self.memory.get(token.casefold(), Counter())
        total = sum(counts.values())
        return [
            {
                "correction": correction,
                "count": count,
                "probability": count / total if total else 0.0,
            }
            for correction, count in counts.most_common()
        ]

    def _replacement_units(self, record: Mapping) -> tuple[str, list[dict]]:
        input_sentence = clean_annotation_suggestion(record["comment"])
        source_tokens = surface_word_tokens(input_sentence)
        segments = align_oolel_segments(
            source_tokens,
            str(record["auto_sentence"]),
        )
        units = []
        for segment in segments:
            source_text = segment["source_text"]
            oolel_text = segment["oolel_text"]
            memory_options = self._memory_options(source_text) if source_text else []
            lookup = (
                self.annotation_service.base_token_suggestions(source_text.casefold())
                if segment["source_count"] == 1
                else None
            )
            suggestions = []
            if oolel_text:
                suggestions.append(oolel_text)
            if source_text:
                suggestions.append(source_text)
            suggestions.extend(option["correction"] for option in memory_options)
            if lookup:
                suggestions.extend(candidate.word for candidate in lookup.candidates)
                if lookup.french_candidate:
                    suggestions.append(lookup.french_candidate)
            suggestions = list(dict.fromkeys(suggestions))[:10]
            candidate_details = (
                {
                    candidate.word: candidate.as_dict()
                    for candidate in lookup.candidates
                }
                if lookup
                else {}
            )
            if lookup and lookup.french_candidate and lookup.french_score is not None:
                candidate_details[lookup.french_candidate] = {
                    "word": lookup.french_candidate,
                    "score": round(lookup.french_score, 4),
                    "pos": "French lookup",
                    "definition": "Review only; never applied automatically",
                }
            if oolel_text:
                candidate_details[oolel_text] = {
                    "word": oolel_text,
                    "score": None,
                    "pos": "Current Oolel replacement",
                    "definition": "Keep the Oolel output unchanged",
                }
            if source_text and source_text.casefold() != oolel_text.casefold():
                candidate_details.setdefault(
                    source_text,
                    {
                        "word": source_text,
                        "score": None,
                        "pos": "Aligned input",
                        "definition": "Restore the original input span",
                    },
                )
            unique_memory = (
                memory_options[0]["correction"]
                if len(memory_options) == 1
                else ""
            )
            units.append(
                {
                    **segment,
                    "suggestions": suggestions,
                    "changed_from_input": (
                        source_text.casefold() != oolel_text.casefold()
                    ),
                    "memory_options": memory_options,
                    "memory_default": unique_memory,
                    "auto_selected": bool(
                        unique_memory
                        and unique_memory.casefold() != oolel_text.casefold()
                    ),
                    "lookup_reason": (
                        lookup.reason
                        if lookup
                        else "Lookup uses one aligned input token only"
                    ),
                    "candidate_details": candidate_details,
                }
            )
        return input_sentence, units

    def decorate_record(self, record: Mapping) -> dict:
        decorated = dict(record)
        input_sentence, replacement_units = self._replacement_units(record)
        decorated["input_sentence"] = input_sentence
        decorated["replacement_units"] = replacement_units
        pair = getattr(self.annotation_service, "external_sentence_suggestions", {}).get(
            int(record["source_index"]), {})
        if pair.get("mono_sentence"):
            mono = decorated["mono_sentence"] = pair["mono_sentence"]
            tokens = surface_word_tokens(input_sentence)
            aligned = align_oolel_segments(tokens, mono)
            reverse = {(s["target_start"], s["target_end"], s["source_start"], s["source_end"])
                       for s in align_oolel_segments(surface_word_tokens(mono), input_sentence)}
            spans = {(s["source_start"], s["source_end"]): s["oolel_text"] for s in aligned
                     if s["source_count"] and s["target_count"] and
                     (s["source_start"], s["source_end"], s["target_start"], s["target_end"]) in reverse}
            f_reverse = {(s["target_start"], s["target_end"], s["source_start"], s["source_end"])
                         for s in align_oolel_segments(surface_word_tokens(record["auto_sentence"]), input_sentence)}
            for unit in replacement_units:
                indices = (unit["source_start"],unit["source_end"],unit["target_start"],unit["target_end"])
                alt = spans.get(indices[:2]) if indices in f_reverse else None
                unit["mono_text"] = alt
                unit["model_disagreement"] = alt is not None and alt != unit["oolel_text"]
                if alt:
                    unit["suggestions"] = list(dict.fromkeys([unit["oolel_text"],unit["source_text"],alt,
                                                             *unit["suggestions"]]))
                    unit["suggestions"] = [s for s in unit["suggestions"] if s]
        decorated["memory_applied_count"] = sum(
            unit["auto_selected"] for unit in decorated["replacement_units"]
        )
        return decorated

    def next_batch(self, after: int = -1, size: int = 20) -> list[dict]:
        if size < 1 or size > 50:
            raise ValueError("Batch size must be between 1 and 50")
        records = []
        seen_positions: set[int] = set()
        cursor = int(after)
        while len(records) < size:
            position = self.annotation_service.next_unannotated_position(cursor)
            if position is None or position in seen_positions:
                break
            seen_positions.add(position)
            decorated = self.decorate_record(
                self.annotation_service.record_at(position)
            )
            # The source-token analysis is needed again only while saving.  It
            # can be large and is not used by the three-step browser workflow.
            decorated.pop("token_rows", None)
            records.append(decorated)
            cursor = position
        return records

    def progress(self) -> dict:
        progress = dict(self.annotation_service.progress())
        progress.update(
            {
                "memory_surface_forms": len(self.memory),
                "memory_confirmations": sum(
                    sum(counts.values()) for counts in self.memory.values()
                ),
            }
        )
        return progress

    def _validate_item(self, item: Mapping) -> tuple[dict, list[dict]]:
        position = int(item["position"])
        record = self.decorate_record(self.annotation_service.record_at(position))
        if int(item["source_index"]) != int(record["source_index"]):
            raise ValueError("Batch item/source index mismatch")
        status = str(item.get("status", ""))
        if status not in VALID_STATUSES:
            raise ValueError("Invalid annotation status")
        corrections = item.get("corrections", [])
        if not isinstance(corrections, list):
            raise ValueError("corrections must be a list")
        replacement_units = record["replacement_units"]
        seen = set()
        normalized = []
        for correction in corrections:
            unit_index = int(correction["unit_index"])
            if unit_index in seen or not 0 <= unit_index < len(replacement_units):
                raise ValueError("Invalid or duplicate Oolel replacement unit")
            seen.add(unit_index)
            expected = replacement_units[unit_index]
            if str(correction.get("observed_oolel", "")) != expected["oolel_text"]:
                raise ValueError("Oolel replacement changed while the batch was open")
            if str(correction.get("source_text", "")) != expected["source_text"]:
                raise ValueError("Aligned input changed while the batch was open")
            normalized.append(
                {
                    "unit_index": unit_index,
                    "source_text": expected["source_text"],
                    "source_start": expected["source_start"],
                    "source_end": expected["source_end"],
                    "correction": str(correction.get("correction", "")).strip(),
                    "confirmation_source": str(
                        correction.get("confirmation_source", "manual")
                    ),
                    "starting_candidate": (correction.get("starting_candidate")
                                           if correction.get("starting_candidate") in expected["suggestions"] else None),
                }
            )
        if status == "keep" and not str(item.get("manual_sentence", "")).strip():
            raise ValueError("A kept row requires a final reviewed sentence")
        return record, normalized

    def _append_memory_rows(self, rows: list[dict]) -> None:
        if not rows:
            return
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.memory_path.is_file() and self.memory_path.stat().st_size > 0
        with self.memory_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=MEMORY_FIELDS)
            if not exists:
                writer.writeheader()
            writer.writerows(rows)

    def save_batch(self, items: list[Mapping]) -> dict:
        if not items:
            raise ValueError("The batch is empty")
        positions = [int(item["position"]) for item in items]
        source_indices = [int(item["source_index"]) for item in items]
        if len(positions) != len(set(positions)) or len(source_indices) != len(
            set(source_indices)
        ):
            raise ValueError("A batch cannot contain duplicate records")
        # Validate the full request before the first append-only write.
        validated = [self._validate_item(item) for item in items]
        saved = 0
        with self.lock:
            for item, (record, explicit_corrections) in zip(items, validated):
                status = str(item["status"])
                manual_sentence = str(item.get("manual_sentence", "")).strip()
                source_token_rows = [
                    {
                        "token": row["token"],
                        "selected": row["token"],
                        "manual": row["token"],
                    }
                    for row in record["token_rows"]
                ]
                self.annotation_service.save(
                    {
                        "position": int(item["position"]),
                        "source_index": int(item["source_index"]),
                        "status": status,
                        "manual_sentence": manual_sentence,
                        "token_rows": source_token_rows,
                        "elapsed_ms": int(item.get("elapsed_ms", 0) or 0),
                        **({"paired_choices": explicit_corrections} if record.get("mono_sentence") else {}),
                    }
                )
                saved += 1
                if status != "keep" or not explicit_corrections:
                    continue
                input_tokens = surface_word_tokens(record["input_sentence"])
                final_alignment = align_oolel_to_input(
                    input_tokens, manual_sentence
                )
                memory_rows = []
                for correction in explicit_corrections:
                    source_text = correction["source_text"]
                    if not source_text:
                        # An Oolel insertion has no stable source key.
                        continue
                    source_start = correction["source_start"]
                    source_end = correction["source_end"]
                    actual_correction = " ".join(
                        part
                        for part in final_alignment[source_start:source_end]
                        if part
                    ).strip()
                    if not actual_correction:
                        continue
                    memory_rows.append(
                        {
                            "saved_utc": _utc_now(),
                            "source_index": int(item["source_index"]),
                            "token_index": correction["unit_index"],
                            "observed_token": source_text,
                            "corrected_text": actual_correction,
                            "sentence_context": record["input_sentence"],
                            "confirmation_source": correction["confirmation_source"],
                        }
                    )
                    self.memory[source_text.casefold()][actual_correction] += 1
                self._append_memory_rows(memory_rows)
        return {
            "saved": saved,
            "progress": self.progress(),
        }
