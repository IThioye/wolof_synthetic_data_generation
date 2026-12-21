"""Isolated preservation and lexical phonetic pilot for the historical MoNoise ranker."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import re
import unicodedata

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from src.annotation.lookup_suggestions import orthographic_variants
from src.config import DATA_DIR, M7_RESULTS_DIR, TRAIN_PARQUET_PATH
from src.modeling.benchmark_data import (
    METHOD_PATHS, canonical_text, load_synthetic_pairs, require_no_held_out_leakage,
)
from src.modeling.clean_identity_tnt import (
    GOLD_PATHS, load_clean, load_gold, sha, surface_key, write,
)
from src.modeling.experiment_runner import frame_fingerprint
from src.modeling.lexical_audit import WORD_PATTERN, align_frame
from src.modeling.metrics import normalization_metrics, normalize_for_evaluation
from src.modeling.monoise_legacy import (
    Candidate, FEATURE_NAMES, N_BASE, NO_EXCLUSION, FormalResources, MoNoiseConfig, MoNoiseNormalizer,
    build_lookups, prepare_sentence, split_units,
)


RESULTS = M7_RESULTS_DIR / "monoise_phonetic_pilot_v1"
LOOKUP = DATA_DIR / "lookup_table_wolof.csv"
LEGACY_COMMIT = "6c7b28822adc3bf63cef37da0f74681c5e3a2abe"
SEED = 2026
ARCHIVED_M4_KEEP_BIAS = -0.1
K = 5
PHONETIC_QUOTA = 2
CHANNEL = "wolof_phonetic"


def _letter_word(text):
    return bool(WORD_PATTERN.fullmatch(text) and any(ch.isalpha() for ch in text))


def without_marks(text):
    # Do not collapse doubled letters, unlike the legacy fold index.
    return "".join(ch for ch in unicodedata.normalize("NFD", canonical_text(text))
                   if not unicodedata.combining(ch))


def valid_lexical_replacement(source, target):
    return (_letter_word(source) and _letter_word(target)
            and without_marks(source) != without_marks(target))


def clean_metrics(frame, predictions):
    source, target = frame["source_text"].tolist(), frame["target_text"].tolist()
    if source != target:
        raise ValueError("This scoring path expects identity references.")
    changed = [normalize_for_evaluation(s) != normalize_for_evaluation(p)
               for s, p in zip(source, predictions, strict=True)]
    return normalization_metrics(source, predictions, target) | {
        "clean_sentences_changed": sum(changed),
        "clean_sentence_change_rate": sum(changed) / len(changed),
    }


def _intersection_mask(frame, keys):
    return frame["source_text"].map(surface_key).isin(keys) | frame["target_text"].map(surface_key).isin(keys)


def _held_out_keys(frames):
    return {surface_key(text) for frame in frames for col in ("source_text", "target_text")
            for text in frame[col]}


def prepare_inputs():
    """Held-out test text is used only to exclude exact/format-equivalent sentences."""
    gold_train = load_gold("train")
    gold_dev = load_gold("dev")
    clean_dev = load_clean("dev")
    held_out = (gold_dev, load_gold("test"), clean_dev, load_clean("test"))
    keys = _held_out_keys(held_out)
    if _intersection_mask(gold_train, keys).any():
        raise ValueError("Gold-train overlaps held-out data under the pilot's strict sentence key.")
    formal = pd.read_parquet(TRAIN_PARQUET_PATH, columns=["wolof"])["wolof"].dropna().astype(str)
    safe_formal = formal.loc[~formal.map(surface_key).isin(keys | _held_out_keys((gold_train,)))]
    # Independent dictionary headwords, not the prebuilt full-corpus word list.
    dictionary = (
        pd.read_csv(LOOKUP, usecols=["word"], dtype=str, keep_default_na=False)["word"]
        .map(canonical_text)
    )
    extra_words = sorted({word for word in dictionary if _letter_word(word)})
    resources = FormalResources.build(safe_formal, extra_words)

    original = load_synthetic_pairs("m4", max_rows=3330, seed=SEED)
    overlap = _intersection_mask(original, keys)
    # Keep the original sampler's rows unless an overlap requires replacement.
    synthetic = original.loc[~overlap].copy()
    if overlap.any():
        pool = load_synthetic_pairs("m4")
        pool = pool.loc[~_intersection_mask(pool, keys) & ~pool["source_id"].isin(original["source_id"])]
        if len(pool) < int(overlap.sum()):
            raise ValueError("Insufficient leakage-screened M4 rows for the 3,330-row recipe.")
        synthetic = pd.concat([synthetic, pool.sample(n=int(overlap.sum()), random_state=SEED)])
    synthetic = synthetic.reset_index(drop=True)
    if len(synthetic) != 3330 or _intersection_mask(synthetic, keys).any():
        raise ValueError("The fixed M4 training sample did not validate.")
    for frame in held_out:
        require_no_held_out_leakage(synthetic, frame)

    manifest = {
        "legacy_commit": LEGACY_COMMIT, "seed": SEED, "keep_bias": ARCHIVED_M4_KEEP_BIAS,
        "formal_rows": len(formal), "formal_rows_excluded": len(formal) - len(safe_formal),
        "dictionary_headwords": len(extra_words), "vocabulary_types": len(resources.vocab_list),
        "m4_rows": len(synthetic), "m4_rows_replaced_for_overlap": int(overlap.sum()),
        "m4_sample_sha256": frame_fingerprint(synthetic),
        "gold_train_sha256": frame_fingerprint(gold_train),
        "gold_dev_sha256": frame_fingerprint(gold_dev),
        "clean_dev_sha256": frame_fingerprint(clean_dev),
        "source_sha256": {str(path): sha(path) for path in
                           (TRAIN_PARQUET_PATH, LOOKUP, METHOD_PATHS["m4"], *GOLD_PATHS.values())},
        "note": "New leakage-screened fit. Historical formal vocabulary was not reused.",
        "test_predictions": False,
    }
    return resources, synthetic, gold_train, gold_dev, clean_dev, manifest


class LexicalShortlist:
    """Two deterministic shortlists with one budget and one unchanged option."""

    def __init__(self, resources, k=K, phonetic_quota=PHONETIC_QUOTA):
        if not 0 <= phonetic_quota <= k:
            raise ValueError("Phonetic quota must fit inside the shortlist.")
        self.vocab = {word for word in resources.vocab_list if _letter_word(word)}
        self.freq = resources.word_counts
        self.k, self.quota = k, phonetic_quota
        self.by_length = {}
        for word in sorted(self.vocab, key=lambda w: (-self.freq[w], w)):
            self.by_length.setdefault(len(word), []).append(word)
        self.phonetic_words = lru_cache(maxsize=8192)(self._phonetic_words)

    def _phonetic_words(self, source):
        best = {}
        for rewritten, steps in orthographic_variants(source):
            if not 0 < steps <= 2:
                continue
            # One extra typo after a rewrite is allowed for longer forms, but
            # not for short/function words where collisions are common.
            radius = int(len(rewritten) >= 5)
            pool = [word for length in range(len(rewritten) - radius, len(rewritten) + radius + 1)
                    for word in self.by_length.get(length, ())]
            for word, residual, _ in process.extract(
                rewritten, pool, scorer=Levenshtein.distance, score_cutoff=radius, limit=30
            ):
                if valid_lexical_replacement(source, word):
                    score = (residual + 0.25 * steps, Levenshtein.distance(source, word),
                             -self.freq[word], word)
                    if word not in best or score < best[word]:
                        best[word] = score
        return tuple(sorted(best, key=best.__getitem__))

    def shortlist(self, model, units, keys, index, *, phonetic):
        source = keys[index]
        keep = Candidate(source, 1, {"original"})
        if units[index].hard_protected or not _letter_word(source):
            return [keep]
        legacy = [deepcopy(c) for c in model._candidates(units, keys, index)
                  if c.consumed == 1 and valid_lexical_replacement(source, c.text)]
        if not phonetic:
            return [keep, *legacy[: self.k]]

        phones = self.phonetic_words(source)
        lookup = {candidate.text: candidate for candidate in legacy}
        for word in phones:
            if word in lookup:
                lookup[word].sources.add(CHANNEL)
        # Reserve up to two places for new phonetic proposals, without
        # increasing total candidate budget. Agreement spends no extra place.
        original_top = {c.text for c in legacy[: self.k]}
        added = [lookup.get(word) or Candidate(word, 1, {CHANNEL})
                 for word in phones if word not in original_top][: self.quota]
        added_words = {c.text for c in added}
        backfill = [c for c in legacy if c.text not in added_words]
        return [keep, *backfill[: self.k - len(added)], *added]


def coverage_audit(model_resources, gold_train, shortlist):
    """No-fit candidate audit on the same Gold-train 1→1 lexical denominator."""
    blocks = align_frame(gold_train, "gold_train")
    keyed_input = gold_train["source_text"].map(canonical_text)
    rows = []
    for video, held in blocks.groupby("video_url"):
        frame = gold_train.loc[gold_train["video_url"].eq(video)]
        mem = gold_train.loc[gold_train["video_url"].ne(video) & ~keyed_input.isin(
            set(frame["source_text"].map(canonical_text))
        )]
        model = MoNoiseNormalizer(model_resources)
        model.gold_lookup, model.gold_rules = build_lookups(
            [prepare_sentence(s, t) for s, t in zip(mem["source_text"], mem["target_text"], strict=True)]
        )
        inputs = frame.set_index("source_id")["source_text"].to_dict()
        tokenized = {sid: split_units(value) for sid, value in inputs.items()}
        for row in held.loc[held["lexical_1to1"]].to_dict("records"):
            source, target = row["source_key"], row["target_key"]
            if not valid_lexical_replacement(source, target):
                continue
            sid, index = row["source_id"], row["source_indices"][0]
            units = tokenized[sid]
            keys = [unit.key for unit in units]
            aligned = len(keys) == len(inputs[sid].split()) and keys[index] == source
            sets = [[c.text for c in shortlist.shortlist(model, units, keys, index, phonetic=mode)[1:]]
                    if aligned else [] for mode in (False, True)]
            rows.append({"source_id": sid, "video": video, "token_index": index,
                         "source": source, "gold": target, "tokenizer_agrees": aligned,
                         "old_candidates": " | ".join(sets[0]), "dual_candidates": " | ".join(sets[1]),
                         "old_hit": target in sets[0], "dual_hit": target in sets[1]})
    details = pd.DataFrame(rows)
    if details.empty:
        raise ValueError("No changed lexical cases for the candidate audit.")
    old, dual = details["old_hit"], details["dual_hit"]
    metrics = {"rows": len(details), "tokenizer_mismatches": int((~details["tokenizer_agrees"]).sum()),
               "legacy_top5": int(old.sum()), "dual_top5": int(dual.sum()),
               "gained": int((dual & ~old).sum()), "lost": int((old & ~dual).sum())}
    return details, metrics


def fit_ranker(resources, synthetic, gold_train, threads=4):
    from threadpoolctl import threadpool_limits

    model = MoNoiseNormalizer(resources, MoNoiseConfig(seed=SEED, keep_bias=ARCHIVED_M4_KEEP_BIAS))
    print(f"Fitting historical M4 ranker on CPU: {len(synthetic)} synthetic, "
          f"{len(gold_train)} Gold; no dev tuning.", flush=True)
    with threadpool_limits(limits=threads):
        model.fit(synthetic, gold_train)
    print("Both gradient-boosting stages fitted.", flush=True)
    return model


def normalize_lexical(model, shortlist, text, *, phonetic):
    units = split_units(text)
    keys = [unit.key for unit in units]
    output = []
    decisions = []
    for i, unit in enumerate(units):
        candidates = shortlist.shortlist(model, units, keys, i, phonetic=phonetic)
        if len(candidates) == 1:
            output.append(unit.raw)
            decisions.append(candidates[0])
            continue
        matrix = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float32)
        for index, candidate in enumerate(candidates):
            # Fixed historical ranker: new candidates use its existing edit
            # distance and context features. No learned phonetic-origin weight.
            matrix[index, :N_BASE] = model._features(candidate, units, keys, i, NO_EXCLUSION)
        scores = model._score(matrix)
        scores[0] += model.config.keep_bias
        best = candidates[int(np.argmax(scores))]
        decisions.append(best)
        output.append(model._render(units, i, best))
    return " ".join(output), decisions


def score_ranker(model, shortlist, gold_dev, clean_dev, threads=4):
    from threadpoolctl import threadpool_limits

    results = []
    examples = []
    word_results = []
    # All three paths use the same fitted ranker and historical KEEP bias.
    blocks = align_frame(gold_dev, "gold_dev")
    with threadpool_limits(limits=threads):
        for name in ("historical_full", "lexical_top5", "lexical_top5_plus_phonetic"):
            print(f"Scoring {name} on Gold-dev and clean-dev", flush=True)
            for split, frame in (("gold_dev", gold_dev), ("clean_dev", clean_dev)):
                texts = frame["source_text"].tolist()
                if name == "historical_full":
                    outputs = [model.normalize(text) for text in texts]
                else:
                    packed = [normalize_lexical(model, shortlist, text,
                                                phonetic=name.endswith("phonetic")) for text in texts]
                    outputs = [item[0] for item in packed]
                    if split == "gold_dev":
                        decisions = dict(zip(frame["source_id"], (item[1] for item in packed), strict=True))
                        sources = frame.set_index("source_id")["source_text"].to_dict()
                        for row in blocks.loc[blocks["lexical_1to1"]].to_dict("records"):
                            sid, source, target = row["source_id"], row["source_key"], row["target_key"]
                            if source != target and not valid_lexical_replacement(source, target):
                                continue
                            i = row["source_indices"][0]
                            units = split_units(sources[sid])
                            if len(units) != len(sources[sid].split()) or units[i].key != source:
                                continue
                            best = decisions[sid][i]
                            word_results.append({"condition": name, "source_id": sid, "token": i,
                                                 "source": source, "gold": target, "prediction": best.text,
                                                 "required_change": source != target,
                                                 "changed": source != best.text, "correct": target == best.text})
                references = frame["target_text"].tolist()
                metrics = (clean_metrics(frame, outputs) if split == "clean_dev"
                           else normalization_metrics(texts, outputs, references))
                results.append({"condition": name, "split": split, **metrics})
                examples.extend({"condition": name, "split": split, "source_id": sid,
                                 "source": s, "reference": t, "prediction": p}
                                for sid, s, t, p in zip(frame["source_id"], texts, references, outputs, strict=True))
    words = pd.DataFrame(word_results)
    grouped = []
    for condition, frame in words.groupby("condition") if not words.empty else []:
        gold_changes = frame["required_change"]
        grouped.append({"condition": condition, "gold_changed_words": int(gold_changes.sum()),
                        "correct_replacements": int((gold_changes & frame["correct"]).sum()),
                        "gold_keep_words": int((~gold_changes).sum()),
                        "incorrect_changes_to_keep_words": int((~gold_changes & frame["changed"]).sum())})
    return pd.DataFrame(results), pd.DataFrame(examples), words, pd.DataFrame(grouped)


def run_dir(kind):
    if not re.fullmatch(r"[a-z_]+", kind):
        raise ValueError("Invalid run type.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = RESULTS / f"{kind}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def save_run(kind, manifest, tables):
    output = run_dir(kind)
    write(output / "manifest.json", manifest | {"top_k_excluding_keep": K, "phonetic_quota": PHONETIC_QUOTA})
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"Saved to {output}")
    return output
