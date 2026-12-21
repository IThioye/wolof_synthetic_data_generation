"""Offline Oolel-Corrector suggestions for human sentence annotation.

The 2B-parameter corrector is intentionally kept outside the Flask request
path. Suggestions are generated once, written with provenance, and then loaded
read-only by the annotation service. Human review remains the only source of
``manual_formal_wolof``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping


OOLEL_MODEL_ID = "soynade-research/Oolel-Corrector"
OOLEL_REVISION = "7843cb00b5cc0581058384320ec74acee5a4d9dc"
OOLEL_LICENSE = "AGPL-3.0"
BASELINE_PROMPT_V1 = (
    "Fix the orthography of this Wolof social media text. "
    "Apply standard rules: correct vowels with diacritics, restore geminates, "
    "fix French-influenced spellings. Keep mixed French/English as-is. "
    "Reply only with <CORRECTION>corrected text</CORRECTION>."
)
CONSERVATIVE_PROMPT_V2 = (
    "Normalize only the Wolof orthography in the social-media sentence below. "
    "Make the smallest meaning-preserving set of edits. Follow these constraints:\n"
    "1. Copy personal names, surnames, place names, organization names, acronyms, "
    "and other named entities exactly as written; do not transliterate, respell, "
    "or recapitalize them.\n"
    "2. Copy intentional French and English spans exactly as written. In particular, "
    "do not Wolofize French words such as 'pour'.\n"
    "3. Preserve the input's sentence-initial capitalization and punctuation. Do not "
    "add a final period, comma, or exclamation mark that is absent from the input.\n"
    "4. Correct Wolof word boundaries when necessary, but keep standard fused Wolof "
    "predicative/temporal forms fused when context licenses them: dama, danga, dafa, "
    "danu/dañu, dangeen; dinaa, dinga, dina, dinanu/dinañu, dingeen. Do not merge or "
    "split mechanically.\n"
    "5. Restore Wolof diacritics and consonant doubling only when required by the "
    "standard lexical form. Do not mechanically change a word-final e to é.\n"
    "6. Do not translate, paraphrase, add words, or remove repeated words.\n"
    "Reply only with <CORRECTION>corrected text</CORRECTION>."
)
PROMPT_PROFILES = {
    "baseline_v1": BASELINE_PROMPT_V1,
    "conservative_v2": CONSERVATIVE_PROMPT_V2,
}
# Compatibility alias for manifests and imports created before prompt profiles.
SYSTEM_PROMPT = BASELINE_PROMPT_V1

CANDIDATE_FIELDS = (
    "source_index",
    "comment",
    "video_url",
    "comment_sha256",
    "selected_utc",
)
SUGGESTION_FIELDS = (
    "source_index",
    "comment_sha256",
    "input_text",
    "suggestion",
    "status",
    "error",
    "model_id",
    "requested_revision",
    "system_prompt_sha256",
    "max_new_tokens",
    "do_sample",
    "generated_utc",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def text_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def comment_dedup_key(value: object) -> str:
    """Ignore presentation differences without folding Wolof spelling variants."""
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFC", value.casefold())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    joiners = {"'": "'", "\u2019": "'", "\u02bc": "'", "-": "-", "\u2010": "-", "\u2011": "-"}
    pieces = []
    for i, ch in enumerate(text):
        if ch in joiners:
            internal = 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()
            pieces.append(joiners[ch] if internal else " ")
        else:
            pieces.append(" " if unicodedata.category(ch).startswith("P") else ch)
    return " ".join("".join(pieces).split())


def _read_csv(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def annotation_history_keys(annotation_roots: Iterable[Path]) -> tuple[set[int], set[str]]:
    """Collect every reviewed or queued source, regardless of review status."""
    paths = set()
    for root in annotation_roots:
        paths.add((root / "gold_annotations.csv").resolve())
        paths.update(path.resolve() for path in (root / "splits").glob("gold_*.csv"))
        paths.update(path.resolve() for path in (root / "campaigns").glob("*/gold_annotations.csv"))
        paths.update(path.resolve() for path in (root / "campaigns").glob("*/oolel_candidates.csv"))
    ids, keys = set(), set()
    for path in sorted(paths):
        for row in _read_csv(path):
            source_index = row.get("source_index")
            if source_index:
                ids.add(int(source_index))
            key = comment_dedup_key(row.get("comment"))
            if key:
                keys.add(key)
    return ids, keys


def append_rows(path: str | Path, rows: Iterable[Mapping], fields: tuple[str, ...]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def select_new_candidates(
    comments,
    *,
    annotated_ids: set[int],
    existing_candidate_ids: set[int],
    limit: int,
    excluded_comment_keys: Iterable[str] = (),
) -> list[dict]:
    """Select the next deterministic, video-interleaved unreviewed rows."""
    if limit < 1:
        raise ValueError("limit must be positive")
    selected: list[dict] = []
    seen_ids = annotated_ids | existing_candidate_ids
    seen_keys = set(excluded_comment_keys)
    for row in comments.itertuples(index=False):
        source_index = int(row.source_index)
        if source_index in seen_ids:
            continue
        key = comment_dedup_key(row.clean_comment)
        if not key or key in seen_keys:
            continue
        comment = row.clean_comment.strip()
        video_url = str(getattr(row, "video_url", ""))
        if video_url == "nan":
            video_url = ""
        selected.append(
            {
                "source_index": source_index,
                "comment": comment,
                "video_url": video_url,
                "comment_sha256": text_sha256(comment),
                "selected_utc": utc_now(),
            }
        )
        seen_ids.add(source_index)
        seen_keys.add(key)
        if len(selected) == limit:
            break
    return selected


def append_candidate_batch(
    path: str | Path,
    comments,
    *,
    annotated_ids: set[int],
    limit: int,
    excluded_comment_keys: Iterable[str] = (),
) -> list[dict]:
    existing = _read_csv(path)
    existing_ids = {int(row["source_index"]) for row in existing}
    selected = select_new_candidates(
        comments,
        annotated_ids=annotated_ids,
        existing_candidate_ids=existing_ids,
        limit=limit,
        excluded_comment_keys=set(excluded_comment_keys) | {
            comment_dedup_key(row.get("comment")) for row in existing
        },
    )
    append_rows(path, selected, CANDIDATE_FIELDS)
    return selected


def parse_oolel_output(raw_text: str) -> str:
    """Extract the correction while retaining a safe fallback for model drift."""
    raw_text = str(raw_text).strip()
    match = re.search(r"<CORRECTION>\s*(.*?)\s*</CORRECTION>", raw_text, re.I | re.S)
    if match:
        return " ".join(match.group(1).split())
    # Some generations omit one or both XML tags despite greedy decoding.
    cleaned = re.sub(r"^\s*<CORRECTION>\s*", "", raw_text, flags=re.I)
    cleaned = re.sub(r"\s*</CORRECTION>\s*$", "", cleaned, flags=re.I)
    return " ".join(cleaned.split())


def clean_annotation_suggestion(text: str) -> str:
    """Match the established gold style without damaging internal joiners.

    The frozen gold targets are lowercase and do not introduce sentence-level
    punctuation. Apostrophes and hyphens surrounded by word characters are
    retained because they can be lexical material in Wolof or French spans.
    """
    normalized = unicodedata.normalize("NFC", str(text)).lower()
    output: list[str] = []
    for index, character in enumerate(normalized):
        if not unicodedata.category(character).startswith("P"):
            output.append(character)
            continue
        previous_is_word = index > 0 and normalized[index - 1].isalnum()
        next_is_word = index + 1 < len(normalized) and normalized[index + 1].isalnum()
        if character in {"'", "’", "-"} and previous_is_word and next_is_word:
            output.append(character)
        else:
            output.append(" ")
    return " ".join("".join(output).split())


def build_cleaned_suggestion_cache(
    raw_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Regenerate a lowercase, surface-punctuation-free cache from raw Oolel."""
    rows = _read_csv(raw_path)
    cleaned_rows = []
    for row in rows:
        cleaned = dict(row)
        if row.get("status") == "success":
            cleaned["suggestion"] = clean_annotation_suggestion(row.get("suggestion", ""))
            if not cleaned["suggestion"]:
                cleaned["status"] = "error"
                cleaned["error"] = "Cleanup produced an empty suggestion"
        cleaned_rows.append(cleaned)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUGGESTION_FIELDS)
        writer.writeheader()
        for row in cleaned_rows:
            writer.writerow({field: row.get(field, "") for field in SUGGESTION_FIELDS})
    temporary.replace(output_path)
    return output_path


def load_suggestion_cache(path: str | Path) -> dict[int, dict]:
    """Load latest successful suggestions and reject ambiguous duplicate input."""
    suggestions: dict[int, dict] = {}
    for row in _read_csv(path):
        if row.get("status") != "success":
            continue
        source_index = int(row["source_index"])
        if not str(row.get("suggestion", "")).strip():
            continue
        suggestions[source_index] = row
    return suggestions


def validate_suggestion_for_comment(row: Mapping, comment: str) -> str:
    expected_hash = text_sha256(comment)
    if row.get("comment_sha256") != expected_hash:
        raise ValueError(
            "Oolel cache/comment mismatch; refusing to show a suggestion for the wrong row"
        )
    suggestion = str(row.get("suggestion", "")).strip()
    if not suggestion:
        raise ValueError("Oolel suggestion is empty")
    return suggestion


@dataclass
class OolelCorrector:
    model_id: str = OOLEL_MODEL_ID
    revision: str = OOLEL_REVISION
    max_new_tokens: int = 256
    system_prompt: str = BASELINE_PROMPT_V1
    local_files_only: bool = False

    def __post_init__(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs = {"dtype": dtype, "device_map": "auto"}
        else:
            # CPU is supported for a smoke test but is not a practical way to
            # generate a large campaign with this 2B-parameter model.
            model_kwargs = {"dtype": torch.float32}
        snapshot_path = snapshot_download(
            repo_id=self.model_id,
            revision=self.revision,
            local_files_only=self.local_files_only,
            allow_patterns=(
                "*.json",
                "*.jinja",
                "*.txt",
                "*.model",
                "*.safetensors",
            ),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot_path,
            local_files_only=True,
            low_cpu_mem_usage=True,
            **model_kwargs,
        )
        self.model.eval()

    def correct(self, text: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": str(text)},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        continuation = generated[:, inputs["input_ids"].shape[1] :]
        raw = self.tokenizer.batch_decode(
            continuation,
            skip_special_tokens=True,
        )[0]
        correction = parse_oolel_output(raw)
        if not correction:
            raise RuntimeError("Oolel returned an empty correction")
        return correction


def generate_pending_suggestions(
    candidates_path: str | Path,
    suggestions_path: str | Path,
    *,
    corrector: OolelCorrector,
) -> dict[str, int]:
    """Generate missing rows with per-example persistence and visible progress."""
    from tqdm.auto import tqdm

    candidates = _read_csv(candidates_path)
    latest = _read_csv(suggestions_path)
    if any((row.get("model_id"), row.get("requested_revision"), row.get("system_prompt_sha256"))
           != (corrector.model_id, corrector.revision, text_sha256(corrector.system_prompt))
           for row in latest):
        raise ValueError("Cache model, revision or prompt mismatch; use a separate campaign/cache.")
    completed = {
        (int(row["source_index"]), row.get("comment_sha256"))
        for row in latest
        if row.get("status") == "success"
    }
    pending = [
        row
        for row in candidates
        if (int(row["source_index"]), row["comment_sha256"]) not in completed
    ]
    successes = failures = 0
    for row in tqdm(pending, desc="Oolel corrections", unit="sentence"):
        base = {
            "source_index": int(row["source_index"]),
            "comment_sha256": row["comment_sha256"],
            "input_text": row["comment"],
            "model_id": corrector.model_id,
            "requested_revision": corrector.revision,
            "system_prompt_sha256": text_sha256(corrector.system_prompt),
            "max_new_tokens": corrector.max_new_tokens,
            "do_sample": False,
            "generated_utc": utc_now(),
        }
        try:
            suggestion = corrector.correct(row["comment"])
            result = {**base, "suggestion": suggestion, "status": "success", "error": ""}
            successes += 1
        except Exception as error:  # persist the failing input before continuing
            result = {
                **base,
                "suggestion": "",
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
            failures += 1
        append_rows(suggestions_path, [result], SUGGESTION_FIELDS)
    return {"pending": len(pending), "successes": successes, "failures": failures}


def write_manifest(
    path: str | Path,
    *,
    campaign: str,
    candidates_path: str | Path,
    suggestions_path: str | Path,
    system_prompt: str = BASELINE_PROMPT_V1,
    model_id: str = OOLEL_MODEL_ID,
    revision: str = OOLEL_REVISION,
) -> Path:
    candidates = _read_csv(candidates_path)
    suggestions = load_suggestion_cache(suggestions_path)
    observed_max_tokens = sorted(
        {
            int(row["max_new_tokens"])
            for row in suggestions.values()
            if str(row.get("max_new_tokens", "")).strip()
        }
    )
    payload = {
        "campaign": campaign,
        "created_or_updated_utc": utc_now(),
        "model_id": model_id,
        "requested_revision": revision,
        "license": OOLEL_LICENSE,
        "task": "human-reviewed annotation assistance",
        "candidate_count": len(candidates),
        "successful_suggestion_count": len(suggestions),
        "system_prompt": system_prompt,
        "system_prompt_sha256": text_sha256(system_prompt),
        "decoding": {
            "do_sample": False,
            "observed_max_new_tokens": observed_max_tokens,
        },
        "human_reference_policy": (
            "Oolel output is a suggestion only; manual_formal_wolof is saved "
            "only after explicit human review."
        ),
        "candidates_path": str(Path(candidates_path).resolve()),
        "suggestions_path": str(Path(suggestions_path).resolve()),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
