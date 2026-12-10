"""Measure MoNoise candidate recall on real Gold pairs before training any ranker.

Candidate recall is the share of gold-aligned spans whose target appears in the
generated candidate set; it is the ceiling for any ranker. No model is fitted.
Only Gold-dev (default) or Gold-train is read; Gold-test is deliberately not
selectable.

Settings compared on the same shared ``FormalResources``:

* ``lexicon_only``       vocabulary/skeleton/fold/split/merge candidates only;
* ``gold_rules_only``    adds character rewrite rules learned from Gold-train;
* ``gold_train_lookup``  adds the Gold-train word lookup as well;
* ``<method>_no_lookup`` rewrite rules from that method plus Gold-train;
* ``<method>``           adds that method's word lookup too.

Comparing ``<method>_no_lookup`` across methods isolates the spelling
knowledge a generator teaches; the gap to ``<method>`` is word memorization.

Outputs (default ``results/monoise_candidate_recall/``): ``summary.csv``,
``hit_sources.csv`` and ``missed_spans_<setting>.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PRETRAINING_TRAIN_PATH, TRAIN_PARQUET_PATH, WOLOF_VOCAB_PATH  # noqa: E402
from src.modeling.benchmark_data import load_locked_gold, load_synthetic_pairs  # noqa: E402
from src.modeling.monoise_normalizer import (  # noqa: E402
    FormalResources,
    LookupList,
    MoNoiseConfig,
    MoNoiseNormalizer,
    build_lookups,
    prepare_sentence,
)

METHODS = ("m1", "m2", "m3", "m4", "m6")


def load_formal_inputs(
    parallel: Path, news: Path, vocabulary: Path
) -> tuple[list[str], list[str], list[str]]:
    sentences: list[str] = []
    extra_words: list[str] = []
    used: list[str] = []
    if parallel.is_file():
        frame = pd.read_parquet(parallel)
        sentences += frame["wolof"].dropna().astype(str).tolist()
        used.append(f"parallel:{parallel.name}")
    else:
        print(f"[skip] parallel corpus not found: {parallel}")
    if news.is_file():
        frame = pd.read_parquet(news)
        if "domain" in frame.columns:
            frame = frame[frame["domain"] == "formal_news"]
        sentences += frame["text"].dropna().astype(str).tolist()
        used.append(f"news:{news.name}")
    else:
        print(f"[skip] formal news corpus not found: {news}")
    if vocabulary.is_file():
        extra_words = [w for w in vocabulary.read_text(encoding="utf-8").splitlines() if w.strip()]
        used.append(f"vocabulary:{vocabulary.name}")
    else:
        print(f"[skip] vocabulary file not found: {vocabulary}")
    if not sentences and not extra_words:
        raise SystemExit(
            "No formal-Wolof source found. Run scripts/download_external_data.py --all "
            "and src/pipelines/build_vocabulary.py, or pass --parallel/--news/--vocabulary."
        )
    return sentences, extra_words, used


def lookups_from(frame: pd.DataFrame) -> tuple[LookupList, LookupList]:
    return build_lookups(
        [prepare_sentence(s, t) for s, t in zip(frame["source_text"], frame["target_text"])]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("dev", "train"), default="dev")
    parser.add_argument("--methods", nargs="*", default=list(METHODS))
    parser.add_argument("--synthetic-rows", type=int, default=3330)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--parallel", type=Path, default=TRAIN_PARQUET_PATH)
    parser.add_argument("--news", type=Path, default=PRETRAINING_TRAIN_PATH)
    parser.add_argument("--vocabulary", type=Path, default=WOLOF_VOCAB_PATH)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "monoise_candidate_recall")
    args = parser.parse_args()

    sentences, extra_words, used = load_formal_inputs(args.parallel, args.news, args.vocabulary)
    resources = FormalResources.build(sentences, extra_words)
    print(f"Formal resources: {len(resources.vocab_list):,} word types from {', '.join(used)}")

    gold = load_locked_gold()
    evaluation = gold[args.split]
    gold_lookup, gold_rules = lookups_from(gold["train"])
    print(f"Evaluating on Gold-{args.split}: {len(evaluation)} sentences")

    def make(
        *, use_lookup: bool, use_rewrites: bool, synthetic: tuple[LookupList, LookupList] | None = None,
        with_gold: bool = True,
    ) -> MoNoiseNormalizer:
        normalizer = MoNoiseNormalizer(
            resources, MoNoiseConfig(use_lookup=use_lookup, use_rewrites=use_rewrites)
        )
        if with_gold:
            normalizer.gold_lookup, normalizer.gold_rules = gold_lookup, gold_rules
        if synthetic is not None:
            normalizer.syn_lookup, normalizer.syn_rules = synthetic
        return normalizer

    settings: dict[str, MoNoiseNormalizer] = {
        "lexicon_only": make(use_lookup=False, use_rewrites=False, with_gold=False),
        "gold_rules_only": make(use_lookup=False, use_rewrites=True),
        "gold_train_lookup": make(use_lookup=True, use_rewrites=True),
    }
    for method in args.methods:
        try:
            synthetic = load_synthetic_pairs(method, max_rows=args.synthetic_rows, seed=args.seed)
        except (FileNotFoundError, ValueError) as error:
            print(f"[skip] {method}: {error}")
            continue
        learned = lookups_from(synthetic)
        settings[f"{method}_no_lookup"] = make(use_lookup=False, use_rewrites=True, synthetic=learned)
        settings[method] = make(use_lookup=True, use_rewrites=True, synthetic=learned)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    source_rows = []
    for name, normalizer in settings.items():
        spans = normalizer.span_diagnostics(evaluation)
        changed = spans[spans["changed"].astype(bool)]
        summary_rows.append(
            {
                "setting": name,
                "split": args.split,
                "aligned_spans": len(spans),
                "changed_spans": len(changed),
                "recall_all": spans["found"].mean() if len(spans) else 0.0,
                "recall_changed": changed["found"].mean() if len(changed) else 0.0,
                "mean_candidates": spans["n_candidates"].mean() if len(spans) else 0.0,
            }
        )
        hits = changed[changed["found"].astype(bool)]
        for source, count in hits["hit_sources"].str.split("|").explode().value_counts().items():
            source_rows.append({"setting": name, "source": source, "changed_hits": int(count)})
        changed[~changed["found"].astype(bool)].to_csv(
            args.output_dir / f"missed_spans_{name}.csv", index=False, encoding="utf-8"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(source_rows).to_csv(args.output_dir / "hit_sources.csv", index=False, encoding="utf-8")
    with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
        print(summary.to_string(index=False))
    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
