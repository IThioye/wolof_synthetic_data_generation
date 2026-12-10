"""Regenerate the benchmark's synthetic datasets (M0-M4, M6) outside the notebooks.

Each method calls the same library functions, with the same parameters, as its
notebook (and as recorded in the committed ``data/synthetic/*_manifest.json``).
Before a manifest is overwritten, its recorded ``output_sha256`` is read so the
run can report whether the regenerated CSV is byte-identical to the frozen one.

M5 (YouTube miner) is intentionally absent: it needs the local raw comment
collection and is excluded from the final comparison.

Examples:
    python scripts/generate_synthetic_datasets.py --methods m4 m2
    python scripts/generate_synthetic_datasets.py --m1-ner off
    python scripts/generate_synthetic_datasets.py --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CMDR_ALIGNMENT_PATH,
    CMDR_MODEL_PATH,
    DATA_DIR,
    FORMAL_TOKEN_LOOKUP_PATH,
    FORMAL_TOKEN_LOOKUP_SEED_PATH,
    GOLD_ANNOTATIONS_PATH,
    GOLD_SPLIT_MANIFEST_PATH,
    GOLD_TRAIN_PATH,
    LEXICON_PATH,
    LINGUISTIC_ANNOTATIONS_PATH,
    M0_IDENTITY_MANIFEST_PATH,
    M0_IDENTITY_PATH,
    M1_BEQI_RULES_MANIFEST_PATH,
    M1_BEQI_RULES_PATH,
    M2_EFLOMAL_MANIFEST_PATH,
    M2_EFLOMAL_PATH,
    M2_EFLOMAL_REVIEW_PATH,
    M3_CMDR_MANIFEST_PATH,
    M3_CMDR_PATH,
    M3_CMDR_REVIEW_PATH,
    M4_OOLEL_MANIFEST_PATH,
    M4_OOLEL_PATH,
    M4_OOLEL_RAW_METADATA_PATH,
    M4_OOLEL_RAW_PATH,
    M4_OOLEL_REJECTED_PATH,
    M4_OOLEL_REVIEW_PATH,
    M6_GOLD_MAPPINGS_PATH,
    M6_LINGUISTIC_MANIFEST_PATH,
    M6_LINGUISTIC_PATH,
    M6_PROFILE_PATH,
    M6_REVIEW_PATH,
    M6_TRANSFORMATIONS_PATH,
    TRAIN_PARQUET_PATH,
)
from src.generation.alignment_benchmarks import (  # noqa: E402
    METHOD_M2,
    METHOD_M3,
    build_alignment_table,
    generate_m2_dataset,
    generate_m3_dataset,
    load_cmdr_resources,
    save_cmdr_resources,
    train_cmdr_model,
    write_alignment_benchmark,
)
from src.generation.benchmark_baselines import (  # noqa: E402
    BEQI_INSPIRED_RULES,
    METHOD_M0,
    METHOD_M1,
    build_beqi_rule_pairs,
    build_identity_pairs,
    load_formal_sources,
    sha256_file,
    write_dataset_and_manifest,
)
from src.generation.gold_linguistic_engine import (  # noqa: E402
    LinguisticConfig,
    build_m6_pairs,
    build_token_lookup,
    learn_linguistic_profile,
    write_m6_outputs,
)
from src.generation.oolel_baseline import (  # noqa: E402
    OOLEL_REVISION,
    add_overlap_flags,
    prepare_oolel,
    write_m4_outputs,
)

BENCHMARK_SEED = 2026
REVIEW_SIZE = 100
NER_MODEL = "Davlan/xlm-roberta-large-ner-hrl"
CMDR_TRAINING_SEED = 42
M2_SUBSTITUTION_RATIO = 0.20
M3_PARAMETERS = dict(
    max_n=2,
    max_substitutions=2,
    embedding_threshold=0.70,
    alignment_threshold=0.01,
    position_sigma=0.35,
)
# Cheap methods first, so useful output appears before the long NER/Word2Vec steps.
EXECUTION_ORDER = ("m0", "m4", "m6", "m2", "m3", "m1")
DEFAULT_METHODS = ("m1", "m2", "m3", "m4", "m6")


@dataclass
class Context:
    args: argparse.Namespace
    _parallel: pd.DataFrame | None = None
    _checked: bool = False

    def verified_parallel_path(self) -> Path:
        if not TRAIN_PARQUET_PATH.is_file():
            raise FileNotFoundError(
                f"Common source corpus missing: {TRAIN_PARQUET_PATH}\n"
                "Restore it with: python scripts/download_external_data.py --all"
            )
        if not self._checked and not self.args.skip_checksum:
            registry = json.loads((DATA_DIR / "external_sources.json").read_text(encoding="utf-8"))
            expected = registry["formal_parallel"]["sha256"]
            actual = sha256_file(TRAIN_PARQUET_PATH)
            if actual != expected:
                raise ValueError(
                    f"{TRAIN_PARQUET_PATH.name} checksum {actual[:12]} does not match the pinned "
                    f"{expected[:12]}. Re-download it, or pass --skip-checksum to proceed anyway."
                )
        self._checked = True
        return TRAIN_PARQUET_PATH

    def parallel(self) -> pd.DataFrame:
        if self._parallel is None:
            self._parallel = pd.read_parquet(self.verified_parallel_path())
        return self._parallel

    def sources(self) -> pd.DataFrame:
        return load_formal_sources(self.verified_parallel_path())


# ------------------------------------------------------------------------- methods
def run_m0(ctx: Context) -> dict:
    sources = ctx.sources()
    m0 = build_identity_pairs(sources)
    assert len(m0) == len(sources) and m0.source_id.is_unique and not m0.changed.any()
    return write_dataset_and_manifest(
        m0, M0_IDENTITY_PATH, M0_IDENTITY_MANIFEST_PATH, method=METHOD_M0,
        input_path=TRAIN_PARQUET_PATH,
        parameters={"transformation": "identity", "common_source_pool": True},
    )


def _ner_spans(sources: pd.DataFrame, batch_size: int) -> dict:
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    print(f"  loading NER model {NER_MODEL} on {'GPU' if device == 0 else 'CPU'} "
          f"({len(sources):,} sentences)")
    ner = pipeline(
        "token-classification", model=NER_MODEL, aggregation_strategy="simple", device=device
    )
    predictions = ner(sources.formal_wolof.tolist(), batch_size=batch_size)
    return {
        source_id: [(entity["start"], entity["end"]) for entity in entities]
        for source_id, entities in zip(sources.source_id, predictions)
    }


def run_m1(ctx: Context) -> dict:
    use_ner = ctx.args.m1_ner == "off"
    sources = ctx.sources()
    spans = _ner_spans(sources, ctx.args.ner_batch_size) if use_ner else {}
    m1 = build_beqi_rule_pairs(sources, spans)
    assert len(m1) == len(sources) and m1.source_id.is_unique
    assert (m1.formal_wolof.str.len() > 0).all() and (m1.informal_wolof.str.len() > 0).all()
    return write_dataset_and_manifest(
        m1, M1_BEQI_RULES_PATH, M1_BEQI_RULES_MANIFEST_PATH, method=METHOD_M1,
        input_path=TRAIN_PARQUET_PATH,
        parameters={
            "rule_count": len(BEQI_INSPIRED_RULES),
            "rule_order_is_significant": True,
            "structural_protection": ["uppercase_acronyms", "numbers"],
            "use_ner": use_ner,
            "ner_model": NER_MODEL if use_ner else None,
            "common_source_pool": True,
        },
    )


def run_m2(ctx: Context) -> dict:
    if not LEXICON_PATH.is_file():
        raise FileNotFoundError(f"Frozen Eflomal lexicon missing: {LEXICON_PATH}")
    parallel = ctx.parallel()
    with LEXICON_PATH.open("rb") as handle:
        lexicon = pickle.load(handle)
    print(f"  Eflomal lexicon: {len(lexicon):,} Wolof entries")
    pairs = generate_m2_dataset(
        parallel, lexicon=lexicon, seed=BENCHMARK_SEED,
        substitution_ratio=M2_SUBSTITUTION_RATIO, entities_by_row=None,
    )
    assert len(pairs) == len(parallel) and pairs["source_id"].is_unique
    assert pairs["formal_wolof"].tolist() == parallel["wolof"].fillna("").astype(str).tolist()
    return write_alignment_benchmark(
        pairs, output_path=M2_EFLOMAL_PATH, review_path=M2_EFLOMAL_REVIEW_PATH,
        manifest_path=M2_EFLOMAL_MANIFEST_PATH, method=METHOD_M2, input_path=TRAIN_PARQUET_PATH,
        artifacts={"eflomal_lexicon": LEXICON_PATH},
        parameters={
            "benchmark_seed": BENCHMARK_SEED,
            "substitution_ratio": M2_SUBSTITUTION_RATIO,
            "use_ner": False,
            "candidate_constraint": "French tokens from the paired row",
            "selection": "highest Eflomal probability with lexical tie-break",
            "postprocessing": "shared M1 Beqi-inspired spelling rules",
        },
        review_size=REVIEW_SIZE, review_seed=BENCHMARK_SEED,
    )


def run_m3(ctx: Context) -> dict:
    parallel = ctx.parallel()
    if (
        not ctx.args.retrain_cmdr
        and CMDR_MODEL_PATH.is_file()
        and CMDR_ALIGNMENT_PATH.is_file()
    ):
        print("  reusing saved CMDR resources (use --retrain-cmdr to rebuild)")
        model, table = load_cmdr_resources(CMDR_MODEL_PATH, CMDR_ALIGNMENT_PATH)
    else:
        print("  training CMDR n-gram embeddings (several minutes)")
        model = train_cmdr_model(
            parallel, max_n=3, vector_size=150, window=10, min_count=2, epochs=20,
            seed=CMDR_TRAINING_SEED,
        )
        table = build_alignment_table(parallel, min_count=3)
        save_cmdr_resources(model, table, CMDR_MODEL_PATH, CMDR_ALIGNMENT_PATH)
    pairs = generate_m3_dataset(
        parallel, model=model, alignment_table=table, seed=BENCHMARK_SEED, entities_by_row=None,
        **M3_PARAMETERS,
    )
    assert len(pairs) == len(parallel) and pairs["source_id"].is_unique
    assert pairs["formal_wolof"].tolist() == parallel["wolof"].fillna("").astype(str).tolist()
    return write_alignment_benchmark(
        pairs, output_path=M3_CMDR_PATH, review_path=M3_CMDR_REVIEW_PATH,
        manifest_path=M3_CMDR_MANIFEST_PATH, method=METHOD_M3, input_path=TRAIN_PARQUET_PATH,
        artifacts={"cmdr_word2vec": CMDR_MODEL_PATH, "cmdr_alignment_table": CMDR_ALIGNMENT_PATH},
        parameters={
            "benchmark_seed": BENCHMARK_SEED,
            "training_seed": CMDR_TRAINING_SEED,
            "stable_hash": "CRC32 UTF-8",
            "workers": 1,
            "max_ngram": M3_PARAMETERS["max_n"],
            "max_substitutions": M3_PARAMETERS["max_substitutions"],
            "embedding_threshold": M3_PARAMETERS["embedding_threshold"],
            "alignment_threshold": M3_PARAMETERS["alignment_threshold"],
            "position_sigma": M3_PARAMETERS["position_sigma"],
            "use_ner": False,
            "selection": "deterministic score with lexical tie-break",
            "postprocessing": "shared M1 Beqi-inspired spelling rules",
        },
        review_size=REVIEW_SIZE, review_seed=BENCHMARK_SEED,
    )


def run_m4(ctx: Context) -> dict:
    for path in (M4_OOLEL_RAW_PATH, M4_OOLEL_RAW_METADATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Pinned Oolel snapshot missing: {path}\n"
                "Restore it with: python scripts/download_external_data.py --all"
            )
    metadata = json.loads(M4_OOLEL_RAW_METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("revision") != OOLEL_REVISION:
        raise ValueError("Local Oolel snapshot has a different revision; re-download it.")
    raw = pd.read_parquet(M4_OOLEL_RAW_PATH)
    if not ctx.args.skip_checksum:
        # Content hash, not file bytes: parquet bytes change with the pyarrow version.
        specification = json.loads(
            (DATA_DIR / "external_sources.json").read_text(encoding="utf-8")
        )["oolel"]
        columns = list(specification["columns"])
        if list(raw.columns) != columns or len(raw) != int(specification["rows"]):
            raise ValueError(
                f"Oolel snapshot has columns {list(raw.columns)} and {len(raw)} rows; expected "
                f"{columns} and {specification['rows']}. Re-download it, or pass --skip-checksum."
            )
        payload = raw[columns].fillna("").astype(str).to_csv(index=False, lineterminator="\n")
        actual = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if actual.casefold() != str(specification["content_sha256"]).casefold():
            raise ValueError(
                f"Oolel content checksum {actual[:12]} does not match the pinned "
                f"{str(specification['content_sha256'])[:12]}. Re-download it, or pass --skip-checksum."
            )
    accepted, audit = prepare_oolel(raw, revision=OOLEL_REVISION)
    assert accepted.source_id.is_unique and accepted.formal_wolof.str.len().gt(0).all()

    common_sources = ctx.sources()
    gold_formal = gold_informal = None
    if GOLD_ANNOTATIONS_PATH.exists():
        annotations = pd.read_csv(GOLD_ANNOTATIONS_PATH).drop_duplicates("source_index", keep="last")
        gold_formal = annotations.get("manual_formal_wolof")
        gold_informal = annotations.get("comment")
    audit = add_overlap_flags(
        audit, common_formal=common_sources.formal_wolof,
        gold_formal=gold_formal, gold_informal=gold_informal,
    )
    return write_m4_outputs(
        accepted, audit, raw_path=M4_OOLEL_RAW_PATH, output_path=M4_OOLEL_PATH,
        rejected_path=M4_OOLEL_REJECTED_PATH, review_path=M4_OOLEL_REVIEW_PATH,
        manifest_path=M4_OOLEL_MANIFEST_PATH, review_size=REVIEW_SIZE, review_seed=BENCHMARK_SEED,
    )


def run_m6(ctx: Context) -> dict:
    from src.annotation.linguistic_annotation_core import build_occurrences

    required = {
        "gold train split": GOLD_TRAIN_PATH,
        "gold split manifest": GOLD_SPLIT_MANIFEST_PATH,
        "linguistic annotations": LINGUISTIC_ANNOTATIONS_PATH,
        "curated token lookup": FORMAL_TOKEN_LOOKUP_PATH,
        "multilingual token lookup seed": FORMAL_TOKEN_LOOKUP_SEED_PATH,
    }
    missing = {name: path for name, path in required.items() if not path.is_file()}
    if missing:
        listing = "\n".join(f"    {name}: {path}" for name, path in missing.items())
        raise FileNotFoundError(
            "M6 needs its reviewed token lookups (they protect French words and names, so "
            "an M6 built without them would not match the frozen dataset):\n"
            f"{listing}\n"
            "  The curated lookup is produced during linguistic review; the seed can be rebuilt "
            "with `python -m src.pipelines.prepare_multilingual_lookup_seed` (needs "
            "data/lookup_table_wolof.csv and Lexique4)."
        )
    config = LinguisticConfig(
        min_mapping_count=1, min_mapping_dominance=0.50,
        min_transformation_count=2, min_transformation_dominance=0.60,
        max_edits_per_sentence=None, seed=BENCHMARK_SEED,
    )
    gold_train = pd.read_csv(
        GOLD_TRAIN_PATH, dtype={"source_index": "string"}, keep_default_na=False
    )
    annotations = pd.read_csv(
        LINGUISTIC_ANNOTATIONS_PATH, dtype={"source_index": "string"}, keep_default_na=False
    )
    latest = annotations.drop_duplicates("occurrence_id", keep="last")
    occurrences = build_occurrences(gold_train)
    if set(latest.occurrence_id) != set(occurrences.occurrence_id):
        raise ValueError("Linguistic annotation coverage no longer matches Gold-train")
    profile = learn_linguistic_profile(latest, gold_train.source_index, config=config)
    assert profile.training_summary["uses_m5_outputs"] is False
    assert profile.training_summary["uses_m1_rules"] is False
    print(f"  profile: {profile.training_summary['mapping_count']} mappings, "
          f"{profile.training_summary['transformation_count']} templates")

    token_lookup = build_token_lookup(
        pd.read_csv(FORMAL_TOKEN_LOOKUP_PATH, keep_default_na=False),
        pd.read_csv(FORMAL_TOKEN_LOOKUP_SEED_PATH, keep_default_na=False),
    )
    sources = ctx.sources()
    pairs = build_m6_pairs(sources, profile, token_lookup, config=config)
    assert len(pairs) == len(sources) and pairs.source_id.tolist() == sources.source_id.tolist()
    return write_m6_outputs(
        pairs, profile, output_path=M6_LINGUISTIC_PATH, mappings_path=M6_GOLD_MAPPINGS_PATH,
        transformations_path=M6_TRANSFORMATIONS_PATH, profile_path=M6_PROFILE_PATH,
        review_path=M6_REVIEW_PATH, manifest_path=M6_LINGUISTIC_MANIFEST_PATH, config=config,
        input_paths={
            "formal_sources": TRAIN_PARQUET_PATH,
            "gold_train": GOLD_TRAIN_PATH,
            "gold_split_manifest": GOLD_SPLIT_MANIFEST_PATH,
            "linguistic_annotations": LINGUISTIC_ANNOTATIONS_PATH,
            "curated_lookup": FORMAL_TOKEN_LOOKUP_PATH,
            "multilingual_lookup_seed": FORMAL_TOKEN_LOOKUP_SEED_PATH,
        },
    )


# method -> (dataset CSV, manifest, runner)
METHODS: dict[str, tuple[Path, Path, Callable[[Context], dict]]] = {
    "m0": (M0_IDENTITY_PATH, M0_IDENTITY_MANIFEST_PATH, run_m0),
    "m1": (M1_BEQI_RULES_PATH, M1_BEQI_RULES_MANIFEST_PATH, run_m1),
    "m2": (M2_EFLOMAL_PATH, M2_EFLOMAL_MANIFEST_PATH, run_m2),
    "m3": (M3_CMDR_PATH, M3_CMDR_MANIFEST_PATH, run_m3),
    "m4": (M4_OOLEL_PATH, M4_OOLEL_MANIFEST_PATH, run_m4),
    "m6": (M6_LINGUISTIC_PATH, M6_LINGUISTIC_MANIFEST_PATH, run_m6),
}


def previously_recorded_hash(manifest_path: Path) -> str | None:
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8")).get("output_sha256")
    except (OSError, ValueError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=list(DEFAULT_METHODS))
    parser.add_argument("--overwrite", action="store_true",
                        help="regenerate methods whose dataset CSV already exists")
    parser.add_argument("--m1-ner", choices=("on", "off"), default="on",
                        help="entity protection for M1 (the frozen M1 used 'on'; needs a ~2 GB model)")
    parser.add_argument("--ner-batch-size", type=int, default=32)
    parser.add_argument("--retrain-cmdr", action="store_true",
                        help="rebuild the CMDR embeddings even if saved resources exist")
    parser.add_argument("--skip-checksum", action="store_true",
                        help="skip the pinned-checksum checks for the parallel corpus and the Oolel snapshot")
    args = parser.parse_args()
    context = Context(args)

    summary = []
    for name in (m for m in EXECUTION_ORDER if m in args.methods):
        dataset_path, manifest_path, runner = METHODS[name]
        print(f"\n[{name}] {dataset_path.name}")
        if dataset_path.is_file() and not args.overwrite:
            print("  skipped: dataset exists (use --overwrite to regenerate)")
            summary.append((name, "skipped", "", "", "", "dataset exists"))
            continue
        previous = previously_recorded_hash(manifest_path)
        started = time.perf_counter()
        try:
            manifest = runner(context)
        except Exception as error:  # keep going so one missing input does not block the others
            print(f"  FAILED: {error}")
            if not isinstance(error, (FileNotFoundError, ValueError)):
                traceback.print_exc()
            summary.append((name, "FAILED", "", "", f"{time.perf_counter() - started:.0f}s", str(error).splitlines()[0]))
            continue
        rows = manifest.get("rows", manifest.get("accepted_rows", ""))
        changed = manifest.get("changed_rows", "")
        recorded = manifest.get("output_sha256")
        if previous is None:
            note = "no earlier manifest to compare"
        elif previous == recorded:
            note = "identical to the previously recorded dataset"
        else:
            note = "differs from the previously recorded dataset hash"
        print(f"  wrote {dataset_path} ({rows} rows, {changed} changed) - {note}")
        summary.append((name, "ok", rows, changed, f"{time.perf_counter() - started:.0f}s", note))

    print("\nSummary")
    print(f"{'method':<7}{'status':<9}{'rows':>8}{'changed':>9}{'time':>8}  note")
    for name, status, rows, changed, elapsed, note in summary:
        print(f"{name:<7}{status:<9}{rows!s:>8}{changed!s:>9}{elapsed:>8}  {note}")
    if any(status == "ok" and name == "m6" for name, status, *_ in summary):
        print("\nM6 manifests are written as provisional; complete the 100-row review and run "
              "finalize_m6_manifest, or pass allow_provisional=True when training.")
    return 1 if any(status == "FAILED" for _, status, *_ in summary) else 0


if __name__ == "__main__":
    sys.exit(main())
