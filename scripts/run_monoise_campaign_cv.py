"""Leave-one-video-out evaluation of the MoNoise ranker on the human-reviewed campaign data.

Pool = locked Gold-train + every ``keep`` row of the campaigns under
``data/annotations/campaigns``. The frozen Gold-dev/Gold-test rows are never read
for training or scoring; the script refuses to run if a pool input overlaps them.
Each fold holds out one YouTube video, trains gold-only MoNoise on the rest
(optionally on a fraction of it, to draw a learning curve) and predicts the held-out
video for every ``keep_bias`` in the grid. ``keep_bias`` is then chosen per fold by
the pooled CER of the *other* folds, so no fold picks its own bias.

Resumable: finished (ablation, fraction, seed, fold) jobs are skipped on rerun.
Results go to ``results/monoise_campaign_cv/<run-name>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PRETRAINING_TRAIN_PATH, TRAIN_PARQUET_PATH, WOLOF_VOCAB_PATH  # noqa: E402
from src.modeling.benchmark_data import load_synthetic_pairs, require_no_held_out_leakage  # noqa: E402
from src.modeling.campaign_pool import load_pool  # noqa: E402
from src.modeling.metrics import normalization_metrics  # noqa: E402

ABLATIONS = {
    "full": dict(use_lookup=True, use_rewrites=True),
    "no_lookup": dict(use_lookup=False, use_rewrites=True),
    "no_rewrites": dict(use_lookup=True, use_rewrites=False),
}
RESULT_FILE = "job_results.jsonl"

_STATE: dict = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", default="cv_v1")
    p.add_argument("--output-root", type=Path, default=ROOT / "results" / "monoise_campaign_cv")
    p.add_argument("--ablations", nargs="+", choices=sorted(ABLATIONS), default=["full", "no_lookup"])
    p.add_argument("--synthetic", nargs="+", default=["none"],
                   help="stage-1 synthetic data: none, m1, m4, or a mix such as m1+m4 (rows split evenly)")
    p.add_argument("--synthetic-rows", type=int, default=3330,
                   help="rows for the non-reverse stage-1 sources, split evenly (as in earlier runs)")
    p.add_argument("--rev-rows", type=int, default=1665,
                   help="extra rows added when the stage-1 spec contains 'rev' (reverse-lookup augmentation)")
    p.add_argument("--rev-rule-prob", type=float, default=0.3,
                   help="chance that a word without a learned variant gets one reversed character rule")
    p.add_argument("--rev-min-rule-count", type=int, default=2,
                   help="a reversed rule must come from at least this many training occurrences")
    p.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0],
                   help="share of each fold's training rows used (learning curve)")
    p.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027])
    p.add_argument("--keep-bias-grid", nargs="+", type=float,
                   default=[-0.6, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5])
    p.add_argument("--max-folds", type=int, default=None, help="smoke test: only the first N folds")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--parallel", type=Path, default=TRAIN_PARQUET_PATH)
    p.add_argument("--news", type=Path, default=PRETRAINING_TRAIN_PATH)
    p.add_argument("--vocabulary", type=Path, default=WOLOF_VOCAB_PATH)
    p.add_argument("--aggregate-only", action="store_true", help="rebuild summaries from saved jobs")
    return p.parse_args()


# ----------------------------------------------------------------------------- worker
def _init_worker(resources, pool, grid, threads, options):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(threads)
    _STATE.update(resources=resources, pool=pool, grid=grid, options=options)


def _cache_inference(model) -> None:
    """Candidates and scores do not depend on keep_bias, so compute them once per position."""
    original_position, original_score = model._position, model._score
    positions: dict = {}
    scores: dict = {}

    def position(units, keys, i, *rest):
        key = (tuple(units), i)
        if key not in positions:
            positions[key] = original_position(units, keys, i, *rest)
        return positions[key]

    def score(matrix):
        if id(matrix) not in scores:
            scores[id(matrix)] = original_score(matrix)
        return scores[id(matrix)]

    model._position, model._score = position, score


def build_reverse_lookup_pairs(train: pd.DataFrame, formal_sentences: list[str], seed: int,
                               rows: int, rule_prob: float, min_rule_count: int) -> pd.DataFrame:
    """Informal variants of formal sentences, learned only from ``train`` pairs.

    Word level: every formal word seen in the training targets gets its observed informal
    spellings (identity counted too), sampled by frequency. Character level: the training
    rewrite rules are reversed (formal segment -> informal segment) and applied to other
    words. Names, numbers and capitalised mid-sentence words are left untouched.
    """
    from collections import Counter
    from src.modeling.monoise_normalizer import (
        build_lookups, prepare_sentence, split_units, transfer_case,
    )

    prepared = [prepare_sentence(a, b) for a, b in zip(train["source_text"], train["target_text"])]
    lookup, rules = build_lookups(prepared)
    variants: dict[str, Counter] = defaultdict(Counter)
    for informal, targets in lookup._counts.items():
        for formal, count in targets.items():
            if formal and " " not in formal and " " not in informal:
                variants[formal][informal] += count
    for formal, counter in variants.items():
        counter[formal] += 1
    reverse_rules: dict[str, Counter] = defaultdict(Counter)
    for informal_seg, targets in rules._counts.items():
        for formal_seg, count in targets.items():
            reverse_rules[formal_seg][informal_seg] += count
    reverse_rules = {f: c for f, c in reverse_rules.items() if sum(c.values()) >= min_rule_count}

    rng = random.Random(seed)
    rule_cache: dict[str, list[tuple[str, int]]] = {}

    def applicable(word: str) -> list[tuple[str, int]]:
        if word not in rule_cache:
            rule_cache[word] = [(seg, sum(c.values())) for seg, c in reverse_rules.items()
                                if len(word) >= 3 and seg in word]
        return rule_cache[word]

    def weighted(counter) -> str:
        items = list(counter.items())
        return rng.choices([k for k, _ in items], weights=[v for _, v in items])[0]

    pairs: list[tuple[str, str]] = []
    order = list(range(len(formal_sentences)))
    rng.shuffle(order)
    for index in order:
        units = split_units(formal_sentences[index])
        if not 3 <= len(units) <= 25:
            continue
        informal_tokens, changed = [], False
        for position, unit in enumerate(units):
            key, new = unit.key, None
            if unit.hard_protected or (position > 0 and unit.core[:1].isupper()):
                pass
            elif key in variants:
                new = weighted(variants[key])
            elif rng.random() < rule_prob:
                options = applicable(key)
                if options:
                    segment = rng.choices([o[0] for o in options], weights=[o[1] for o in options])[0]
                    start = rng.choice([i for i in range(len(key)) if key.startswith(segment, i)])
                    new = key[:start] + weighted(reverse_rules[segment]) + key[start + len(segment):]
            if new is not None and new != key:
                changed = True
                informal_tokens.append(unit.prefix + transfer_case(unit.core, new) + unit.suffix)
            else:
                informal_tokens.append(unit.raw)
        if changed:
            pairs.append((" ".join(informal_tokens), " ".join(unit.raw for unit in units)))
            if len(pairs) == rows:
                break
    frame = pd.DataFrame(pairs, columns=["source_text", "target_text"])
    frame["source_id"] = [f"rev:{i}" for i in range(len(frame))]
    frame["method"] = "reverse_lookup"
    return frame


def build_synthetic(spec: str, seed: int, train: pd.DataFrame) -> pd.DataFrame | None:
    if spec == "none":
        return None
    options = _STATE["options"]
    parts = spec.split("+")
    base = [m for m in parts if m != "rev"]
    frames = [load_synthetic_pairs(m, max_rows=options["synthetic_rows"] // len(base), seed=seed) for m in base]
    if "rev" in parts:
        if "formal" not in _STATE:
            _STATE["formal"] = pd.read_parquet(options["parallel"])["wolof"].dropna().astype(str).tolist()
        frames.append(build_reverse_lookup_pairs(
            train, _STATE["formal"], seed, options["rev_rows"],
            options["rev_rule_prob"], options["rev_min_rule_count"]))
    return pd.concat(frames, ignore_index=True)


def run_job(job: dict) -> dict:
    from dataclasses import replace
    from src.modeling.monoise_normalizer import MoNoiseConfig, MoNoiseNormalizer

    started = time.time()
    pool, resources = _STATE["pool"], _STATE["resources"]
    test = pool[pool["video_url"].eq(job["video"])].reset_index(drop=True)
    train = pool[~pool["video_url"].eq(job["video"])]
    if job["fraction"] < 1.0:
        keep = max(2, round(job["fraction"] * len(train)))
        picked = random.Random(job["seed"] * 1009 + job["fold"]).sample(range(len(train)), keep)
        train = train.iloc[sorted(picked)]
    train = train.reset_index(drop=True)

    config = replace(MoNoiseConfig(), seed=job["seed"], **ABLATIONS[job["ablation"]])
    synthetic = build_synthetic(job["synthetic"], job["seed"], train)
    if synthetic is not None:
        require_no_held_out_leakage(synthetic, test)
    model = MoNoiseNormalizer(resources, config).fit(synthetic, train)
    fit_seconds = time.time() - started
    recall = model.candidate_recall(test)
    _cache_inference(model)
    predictions = {}
    for bias in _STATE["grid"]:
        model.config.keep_bias = bias
        predictions[str(bias)] = [model.normalize(text) for text in test["source_text"]]
    return {
        **job, "train_rows": len(train), "synthetic_rows": 0 if synthetic is None else len(synthetic), "test_rows": len(test),
        "test_source_ids": test["source_id"].tolist(), "predictions": predictions,
        "candidate_recall": recall, "fit_seconds": round(fit_seconds, 1),
        "total_seconds": round(time.time() - started, 1),
    }


# ----------------------------------------------------------------------------- aggregation
def _job_key(job: dict) -> tuple:
    return (job.get("synthetic", "none"), job["ablation"], job["fraction"], job["seed"], job["fold"])


def load_results(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _metrics(rows: pd.DataFrame, predictions: list[str]) -> dict:
    return normalization_metrics(list(rows["source_text"]), predictions, list(rows["target_text"]))


def aggregate(run_dir: Path, pool: pd.DataFrame, grid: list[float]) -> None:
    results = load_results(run_dir / RESULT_FILE)
    if not results:
        print("No finished jobs to aggregate.")
        return
    by_id = pool.set_index("source_id")
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        groups[(r.get("synthetic", "none"), r["ablation"], r["fraction"], r["seed"])].append(r)

    def rows_of(r):
        return by_id.loc[r["test_source_ids"]].reset_index()

    pooled_rows, video_rows = [], []
    for (synthetic, ablation, fraction, seed), folds in sorted(groups.items()):
        if len(folds) < 2:
            continue
        folds = sorted(folds, key=lambda r: r["fold"])
        frames = [rows_of(r) for r in folds]
        chosen_all: list[str] = []
        for i, fold in enumerate(folds):
            others = [j for j in range(len(folds)) if j != i]
            best_bias = min(grid, key=lambda b: (
                _metrics(pd.concat([frames[j] for j in others]),
                         [p for j in others for p in folds[j]["predictions"][str(b)]])["cer"], abs(b)))
            predictions = fold["predictions"][str(best_bias)]
            m = _metrics(frames[i], predictions)
            video_rows.append(dict(synthetic=synthetic, ablation=ablation, fraction=fraction, seed=seed, video=fold["video"],
                                   train_rows=fold["train_rows"], test_rows=fold["test_rows"],
                                   keep_bias=best_bias, **{k: m[k] for k in ("cer", "wer", "chrf", "correction_f1")},
                                   candidate_recall=fold["candidate_recall"]["candidate_recall"]))
            chosen_all.append(predictions)
        flat = pd.concat(frames, ignore_index=True)
        m = _metrics(flat, [p for chunk in chosen_all for p in chunk])
        ident = _metrics(flat, list(flat["source_text"]))
        pooled_rows.append(dict(
            synthetic=synthetic, ablation=ablation, fraction=fraction, seed=seed, folds=len(folds),
            mean_train_rows=float(np.mean([f["train_rows"] for f in folds])), test_rows=len(flat),
            cer=m["cer"], wer=m["wer"], chrf=m["chrf"], exact_match=m["exact_match"],
            correction_precision=m["correction_precision"], correction_recall=m["correction_recall"],
            correction_f1=m["correction_f1"], overcorrection_rate=m["overcorrection_rate"],
            identity_cer=ident["cer"], identity_wer=ident["wer"],
            candidate_recall=float(np.mean([f["candidate_recall"]["candidate_recall"] for f in folds])),
            candidate_recall_changed=float(np.mean([f["candidate_recall"]["candidate_recall_changed"] for f in folds])),
        ))
    seed_table = pd.DataFrame(pooled_rows)
    video_table = pd.DataFrame(video_rows)
    if seed_table.empty:
        print("Not enough folds finished yet to aggregate.")
        return
    keys = ["synthetic", "ablation", "fraction"]
    metric_cols = [c for c in seed_table.columns if c not in keys + ["seed"]]
    curve = seed_table.groupby(keys)[metric_cols].mean().reset_index()
    curve["cer_seed_std"] = seed_table.groupby(keys)["cer"].std(ddof=0).fillna(0).values
    seed_table.to_csv(run_dir / "pooled_by_seed.csv", index=False)
    video_table.to_csv(run_dir / "per_video.csv", index=False)
    curve.to_csv(run_dir / "learning_curve.csv", index=False)
    per_video_full = (video_table.groupby(["synthetic", "ablation", "fraction", "video"])
                      [["cer", "wer", "correction_f1", "keep_bias", "train_rows", "test_rows"]].mean().reset_index())
    per_video_full.to_csv(run_dir / "per_video_mean.csv", index=False)
    write_summary(run_dir, curve, per_video_full, pool)


def write_summary(run_dir: Path, curve: pd.DataFrame, per_video: pd.DataFrame, pool: pd.DataFrame) -> None:
    lines = ["# MoNoise leave-one-video-out results", "",
             f"Pool: {len(pool)} reviewed pairs from {pool['video_url'].nunique()} videos. "
             "keep_bias chosen on the other folds; metrics pooled over all held-out rows, mean over seeds.", ""]
    for (synthetic, ablation), table in curve.groupby(["synthetic", "ablation"]):
        lines += [f"## stage 1 = {synthetic}, ablation = {ablation}", "",
                  "| fraction | train rows/fold | CER | WER | chrF | correction F1 | precision | recall | overcorr. | cand. recall | identity CER |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in table.sort_values("fraction").iterrows():
            lines.append(f"| {r.fraction:.2f} | {r.mean_train_rows:.0f} | {r.cer:.4f} (+/-{r.cer_seed_std:.4f}) | {r.wer:.4f} | "
                         f"{r.chrf:.1f} | {r.correction_f1:.3f} | {r.correction_precision:.3f} | {r.correction_recall:.3f} | "
                         f"{r.overcorrection_rate:.3f} | {r.candidate_recall:.3f} | {r.identity_cer:.4f} |")
        lines.append("")
        if len(table) >= 3:
            x = np.log2(table["mean_train_rows"].to_numpy())
            slope, intercept = np.polyfit(x, table["cer"].to_numpy(), 1)
            lines += [f"Log-linear fit: CER changes by {slope:+.4f} per doubling of training rows "
                      f"(rough guide only; with so few videos it will flatten, not continue).", ""]
    top = curve["fraction"].max()
    lines += [f"## Per held-out video (fraction {top:.2f}, mean over seeds)", "",
              "| stage 1 | ablation | video | train | test | CER | WER | F1 | keep_bias |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in per_video[per_video["fraction"].eq(top)].iterrows():
        lines.append(f"| {r.synthetic} | {r.ablation} | {r.video.rsplit('=', 1)[-1]} | {r.train_rows:.0f} | {r.test_rows:.0f} | "
                     f"{r.cer:.4f} | {r.wer:.4f} | {r.correction_f1:.3f} | {r.keep_bias:.2f} |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


# ----------------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    run_dir = args.output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pool = load_pool()
    videos = sorted(pool["video_url"].unique())
    if args.max_folds:
        videos = videos[: args.max_folds]
    print(f"Pool: {len(pool)} pairs, {len(videos)} folds (videos): "
          + ", ".join(f"{v.rsplit('=', 1)[-1]}={int(pool['video_url'].eq(v).sum())}" for v in videos), flush=True)
    if args.aggregate_only:
        aggregate(run_dir, pool, args.keep_bias_grid)
        return

    protocol = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    protocol.update(pool_rows=len(pool), videos=videos, started_utc=datetime.now(timezone.utc).isoformat())
    (run_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print("Building formal resources (vocabulary, bigram LM, indexes)...", flush=True)
    from src.modeling.monoise_normalizer import load_formal_resources
    t0 = time.time()
    resources, used = load_formal_resources(args.parallel, args.news, args.vocabulary)
    print(f"  {len(resources.vocab_list)} word types from {used} in {time.time() - t0:.0f}s", flush=True)

    done = {_job_key(r) for r in load_results(run_dir / RESULT_FILE)}
    jobs = [dict(synthetic=y, ablation=a, fraction=f, seed=s, fold=i, video=v)
            for y in args.synthetic for a in args.ablations for f in args.fractions for s in args.seeds
            for i, v in enumerate(videos) if (y, a, f, s, i) not in done]
    total = len(jobs)
    print(f"{total} jobs to run ({len(done)} already finished), {args.workers} workers", flush=True)
    threads = max(1, (os.cpu_count() or 8) // max(1, args.workers))
    started = time.time()
    finished = 0
    if total:
        with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                 initargs=(resources, pool, args.keep_bias_grid, threads, dict(
                                     synthetic_rows=args.synthetic_rows, rev_rows=args.rev_rows,
                                     rev_rule_prob=args.rev_rule_prob,
                                     rev_min_rule_count=args.rev_min_rule_count, parallel=args.parallel))) as executor, \
                open(run_dir / RESULT_FILE, "a", encoding="utf-8") as sink:
            futures = {executor.submit(run_job, j): j for j in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    result = future.result()
                except Exception as error:  # keep going; failed jobs are retried on rerun
                    print(f"  FAILED {job}: {error!r}", flush=True)
                    continue
                sink.write(json.dumps(result, ensure_ascii=False) + "\n")
                sink.flush()
                finished += 1
                elapsed = time.time() - started
                eta = elapsed / finished * (total - finished)
                print(f"[{finished}/{total}] stage1={job['synthetic']} {job['ablation']} frac={job['fraction']} seed={job['seed']} "
                      f"video={job['video'].rsplit('=', 1)[-1]} train={result['train_rows']} "
                      f"test={result['test_rows']} ({result['total_seconds']}s) "
                      f"elapsed {elapsed / 60:.1f}m, ETA {eta / 60:.1f}m", flush=True)
    aggregate(run_dir, pool, args.keep_bias_grid)
    print(f"\nDone. Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
