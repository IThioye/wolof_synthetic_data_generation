"""Paired clean-sentence supervision pilot for the frozen five-method TNT benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from src.config import (
    GOLD_DEV_PATH, GOLD_SPLIT_MANIFEST_PATH, GOLD_TEST_PATH, GOLD_TRAIN_PATH,
    M7_RESULTS_DIR, M7_RUNS_DIR,
)
from src.modeling.benchmark_data import (
    METHOD_PATHS, assemble_training_data, canonical_text, load_gold_split,
    load_synthetic_pairs,
)
from src.modeling.compact_benchmark_runner import CompactBenchmarkTrainingConfig
from src.modeling.experiment_runner import frame_fingerprint, run_condition
from src.modeling.metrics import normalization_metrics
from src.modeling.seq2seq_benchmark import evaluate_checkpoint


HISTORICAL = "tnt_edit_gold_dev_v4"
EXPERIMENT = "tnt_clean_identity_v1"
OLD_RESULTS = M7_RESULTS_DIR / HISTORICAL
RESULTS = M7_RESULTS_DIR / EXPERIMENT
RUNS = M7_RUNS_DIR / EXPERIMENT
METHODS = ("m1", "m2", "m3", "m4", "m6")
ARMS = ("m1_gold", "m1_gold_clean")
GOLD_PATHS = {"train": GOLD_TRAIN_PATH, "dev": GOLD_DEV_PATH, "test": GOLD_TEST_PATH}
SIZES = {"train": 36, "dev": 100, "test": 100}
SPLIT_SEED = 2026
MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors")


@dataclass(frozen=True)
class PairedConfig(CompactBenchmarkTrainingConfig):
    optimizer_step_budget: int = 100
    eval_every_optimizer_steps: int = 25


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_signature(path):
    return {name: sha(path / name) for name in MODEL_FILES}


def old_path(value):
    path = Path(value)
    if path.exists():
        return path
    # Rebase a historical Windows path after moving the workspace.
    tail = str(value).replace("\\", "/").split(f"/{HISTORICAL}/", 1)
    if len(tail) == 2:
        path = M7_RUNS_DIR / HISTORICAL / tail[1]
    if not path.exists():
        raise FileNotFoundError(f"Historical TNT artifact missing: {value}")
    return path


def load_gold(split):
    path = GOLD_PATHS[split]
    locked = read(GOLD_SPLIT_MANIFEST_PATH)["splits"][split]
    if sha(path) != locked["sha256"]:
        raise ValueError(f"Gold-{split} differs from its locked hash.")
    return load_gold_split(path, split)


def historical_model(method):
    entry = read(OLD_RESULTS / "frozen_test_manifest.json")["selections"][method]
    manifest = old_path(entry["selected_run_manifest"])
    if sha(manifest) != entry["selected_run_manifest_sha256"]:
        raise ValueError(f"Frozen {method} run manifest has changed.")
    checkpoint = old_path(entry["selected_checkpoint"])
    return checkpoint, read(manifest)


def original_synthetic_parent(method):
    _, adapted = historical_model(method)
    path = old_path(adapted["configuration"]["model_name_or_path"])
    manifest = path.parent / "run_manifest.json"
    record = read(manifest)
    if (
        record["regime"] != "synthetic_pretrain"
        or record["method"] != method
        or record["experiment_status"] != "complete"
        or adapted["parent_manifest_sha256"] != sha(manifest)
    ):
        raise ValueError(f"Could not verify the original stage-one model for {method}.")
    return path, manifest, record, adapted


def reconstruct_matched():
    """Mirror the historical sampler without invoking its output-writing runner."""
    protocol = read(OLD_RESULTS / "protocol.json")["protocol"]
    seed, n = protocol["seed"], protocol["matched_unique_rows"]
    unique = {}
    for method in METHODS:
        frame = assemble_training_data(
            load_synthetic_pairs(method, allow_provisional=True), None,
            regime="synthetic_only", seed=seed,
        )
        frame["target_key"] = frame["target_text"].map(canonical_text)
        unique[method] = frame.drop_duplicates("target_key", keep="first").reset_index(drop=True)
    common = set.intersection(*(set(frame["target_key"]) for frame in unique.values()))
    selected = set(pd.Series(sorted(common), dtype=str).sample(n=n, random_state=seed))
    target_reference = unique["m4"].set_index("target_key")["target_text"]
    matched = {}
    for method, frame in unique.items():
        result = frame.loc[frame["target_key"].isin(selected)].copy()
        result["target_text"] = result["target_key"].map(target_reference)
        result = result.drop(columns="target_key").sort_values("target_text", kind="stable").reset_index(drop=True)
        _, _, stage, _ = original_synthetic_parent(method)
        if frame_fingerprint(result) != stage["training_sha256"]:
            raise ValueError(f"Reconstructed sample does not match training fingerprint: {method}")
        matched[method] = result
    return matched


def surface_key(text):
    """Also catch duplicates that differ only in punctuation or token spacing."""
    return "".join(character for character in canonical_text(text) if character.isalnum())


def text_screen(text, vocab):
    if not 20 <= len(text) <= 180:
        return "length_outside_20_180"
    if (
        re.search(r"https?://|www\.|[@<>]|__|\ufffd", text, re.I)
        or sum(character.isalpha() for character in text) / len(text) < 0.55
        or len(text.split()) < 4
    ):
        return "formatting_or_low_letter_ratio"
    if any(character not in vocab for character in text):
        return "unknown_checkpoint_character"
    return None


def sample_clean(formal, excluded, vocab, sizes=SIZES, seed=SPLIT_SEED):
    seen = set(excluded)
    rows = []
    counts = Counter()
    for row in formal.sort_values("source_id", kind="stable").itertuples(index=False):
        text = " ".join(str(row.target_text).split())
        key = surface_key(text)
        if not key or key in seen:
            counts["overlap_duplicate_or_empty"] += 1
            continue
        reason = text_screen(text, vocab)
        if reason:
            counts[reason] += 1
            continue
        seen.add(key)
        rows.append({
            "source_id": f"clean:{row.source_id}", "method": "formal_identity",
            "source_type": "formal_identity", "source_text": text, "target_text": text,
        })
    counts["eligible_unique"] = len(rows)
    if len(rows) < sum(sizes.values()):
        raise ValueError(f"Too few clean rows after screening: {dict(counts)}")
    sample = pd.DataFrame(rows).sample(n=sum(sizes.values()), random_state=seed)
    splits = {}
    start = 0
    for split, size in sizes.items():
        splits[split] = sample.iloc[start : start + size].reset_index(drop=True)
        start += size
    return splits, dict(counts)


def prepare():
    folder = RESULTS / "splits"
    if (folder / "manifest.json").exists():
        stored = read(folder / "manifest.json")
        for split in SIZES:
            load_clean(split, stored)
        print(f"Reused verified clean splits: {folder}")
        return
    matched = reconstruct_matched()
    gold = {split: load_gold(split) for split in GOLD_PATHS}  # only for exclusion here
    excluded = {
        surface_key(text)
        for frame in [*matched.values(), *gold.values()]
        for field in ("source_text", "target_text")
        for text in frame[field]
    }
    checkpoints = {method: historical_model(method)[0] for method in ("gold", *METHODS)}
    parent, _, _, _ = original_synthetic_parent("m1")
    vocabs = [set(read(path / "tokenizer.json")["model"]["vocab"])
              for path in (*checkpoints.values(), parent)]
    vocab = set.intersection(*vocabs)
    formal = load_synthetic_pairs("m0")
    splits, counts = sample_clean(formal, excluded, vocab)
    folder.mkdir(parents=True, exist_ok=True)
    entries = {}
    for split, frame in splits.items():
        path = folder / f"clean_{split}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        entries[split] = {"rows": len(frame), "sha256": sha(path)}
    write(folder / "manifest.json", {
        "experiment": EXPERIMENT, "sampling_seed": SPLIT_SEED,
        "scope": "formal parallel-corpus identity; not human-validated YouTube Gold",
        "exclusion": "alphanumeric casefolded NFC, both sides of verified matched samples and all Gold splits",
        "screening": counts, "splits": entries,
        "formal_corpus_sha256": sha(METHOD_PATHS["m0"]),
        "gold_sha256": {split: sha(path) for split, path in GOLD_PATHS.items()},
        "matched_frame_sha256": {method: frame_fingerprint(frame) for method, frame in matched.items()},
        "models": {method: model_signature(path) for method, path in checkpoints.items()},
        "m1_parent": model_signature(parent),
    })
    print(f"Prepared {SIZES}; {counts['eligible_unique']:,} screened candidate sentences. {folder}")


def load_clean(split, manifest=None):
    folder = RESULTS / "splits"
    if manifest is None:
        manifest = read(folder / "manifest.json")
    path = folder / f"clean_{split}.csv"
    entry = manifest["splits"][split]
    if sha(path) != entry["sha256"]:
        raise ValueError(f"Clean-{split} differs from its locked hash.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if (
        len(frame) != entry["rows"] or frame["source_id"].duplicated().any()
        or frame["source_text"].ne(frame["target_text"]).any()
    ):
        raise ValueError(f"Invalid identity rows in clean-{split}.")
    return frame


def config_from(record, cls=CompactBenchmarkTrainingConfig, **overrides):
    values = {field.name: record["configuration"][field.name]
              for field in fields(cls) if field.name in record["configuration"]}
    return cls(**(values | overrides))


def score(checkpoint, frame, config, out, split):
    result = evaluate_checkpoint(checkpoint, frame, output_dir=out, config=config, split_name=split)
    metrics = result["metrics"]
    if split.startswith("clean_"):
        metrics = metrics | {"clean_sentences_changed": round(len(frame) * (1 - metrics["exact_match"]))}
    return metrics


def baseline():
    frame = load_clean("dev")
    manifest = read(RESULTS / "splits" / "manifest.json")
    texts = frame["source_text"].tolist()
    results = [{"condition": "m0_identity", **normalization_metrics(texts, texts, texts),
                "clean_sentences_changed": 0}]
    for method in ("gold", *METHODS):
        checkpoint, record = historical_model(method)
        if model_signature(checkpoint) != manifest["models"][method]:
            raise ValueError(f"Frozen model assets changed: {method}")
        print(f"[clean-dev] frozen {method}", flush=True)
        metrics = score(checkpoint, frame, config_from(record),
                        RESULTS / "frozen_clean_dev" / method, "clean_dev")
        results.append({"condition": method, **metrics})
    summary = pd.DataFrame(results)
    summary.to_csv(RESULTS / "frozen_clean_dev" / "summary.csv", index=False)
    print(summary[["condition", "clean_sentences_changed", "cer", "wer"]].to_string(index=False))


def train_arm(arm):
    manifest = read(RESULTS / "splits" / "manifest.json")
    parent, parent_manifest, _, adapted = original_synthetic_parent("m1")
    if model_signature(parent) != manifest["m1_parent"]:
        raise ValueError("M1 stage-one assets changed after split preparation.")
    gold_train, dev = load_gold("train"), load_gold("dev")
    clean_train = load_clean("train", manifest)
    train = gold_train if arm == "m1_gold" else pd.concat(
        [gold_train, clean_train], ignore_index=True
    )
    config = config_from(adapted, PairedConfig,
                         model_name_or_path=str(parent), generated_eval_interval_epochs=1)
    record = run_condition(train, dev, method=arm, regime="paired_identity",
                           seed=config.seed, config=config, runs_dir=RUNS,
                           rerun=False, resume=True, parent_manifest_path=parent_manifest)
    attempt = Path(record["attempt_dir"])
    if read(attempt / "trainer_state.json")["global_step"] != config.optimizer_step_budget:
        raise ValueError(f"{arm} did not complete the fixed optimizer-step budget.")
    checkpoint = Path(record["best_model_path"])
    metrics = score(checkpoint, load_clean("dev", manifest), config,
                    RESULTS / "pilot_dev" / arm, "clean_dev")
    write(RESULTS / "pilot_dev" / arm / "selection.json", {
        "checkpoint": str(checkpoint), "checkpoint_signature": model_signature(checkpoint),
        "training_manifest": str(attempt / "run_manifest.json"),
        "training_manifest_sha256": sha(attempt / "run_manifest.json"),
        "step_budget": config.optimizer_step_budget, "noisy_dev": record["development_metrics"],
        "clean_dev": metrics,
    })
    print(pd.DataFrame([{"split": "gold_dev", **record["development_metrics"]},
                        {"split": "clean_dev", **metrics}]).to_string(index=False))
    rows = []
    for condition in ARMS:
        path = RESULTS / "pilot_dev" / condition / "selection.json"
        if path.is_file():
            selection = read(path)
            rows.extend({"condition": condition, "split": split, **selection[key]}
                        for split, key in (("gold_dev", "noisy_dev"), ("clean_dev", "clean_dev")))
    pd.DataFrame(rows).to_csv(RESULTS / "pilot_dev" / "summary.csv", index=False)


def final():
    selections = {arm: read(RESULTS / "pilot_dev" / arm / "selection.json") for arm in ARMS}
    frozen = RESULTS / "pilot_test" / "selection_lock.json"
    if frozen.exists() and read(frozen) != selections:
        raise ValueError("Test selections already locked to different checkpoints.")
    if (frozen.parent / "summary.csv").exists():
        raise FileExistsError("Final evaluation already complete.")
    records = {}
    for arm, row in selections.items():
        checkpoint = Path(row["checkpoint"])
        path = Path(row["training_manifest"])
        if model_signature(checkpoint) != row["checkpoint_signature"] or sha(path) != row["training_manifest_sha256"]:
            raise ValueError(f"Pilot assets no longer match the selection: {arm}")
        records[arm] = read(path)
    write(frozen, selections)
    splits = {"gold_test": load_gold("test"), "clean_test": load_clean("test")}
    rows = []
    for arm, row in selections.items():
        for split, frame in splits.items():
            rows.append({"condition": arm, "split": split, **score(
                Path(row["checkpoint"]), frame, config_from(records[arm], PairedConfig),
                frozen.parent / arm, split,
            )})
    summary = pd.DataFrame(rows)
    summary.to_csv(frozen.parent / "summary.csv", index=False)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("baseline")
    commands.add_parser("train").add_argument("--arm", required=True, choices=ARMS)
    commands.add_parser("final").add_argument("--confirm", action="store_true", required=True)
    args = parser.parse_args()
    if args.command == "train":
        train_arm(args.arm)
    else:
        {"prepare": prepare, "baseline": baseline, "final": final}[args.command]()


if __name__ == "__main__":
    main()
