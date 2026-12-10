"""Run the MoNoise-style evaluator across benchmark conditions (Gold-dev by default).

Every (condition, ablation, seed) trains stage 1 on that condition's matched
synthetic rows, stage 2 on Gold-train, selects ``keep_bias`` on Gold-dev, and
records Gold-dev metrics. Conditions: ``gold`` (Gold-train only) and the
synthetic methods m1-m6 (matched ``--synthetic-rows`` sample per seed).

Ablations:
    full                   word lookup + learned rewrite rules
    no_lookup              rewrite rules only (spelling generalization)
    no_rewrites            word lookup only (word memorization)
    no_lookup_no_rewrites  lexicon candidates only

Results go to ``results/monoise_benchmark/<run-name>/`` and are resumable: rerun
the same command to skip finished (condition, ablation, seed) triples. Use a new
``--run-name`` for a new experiment; existing frozen results are never touched.

Runs are independent, so ``--workers N`` trains N of them in parallel processes
(the work is CPU-bound Python; a GPU does not help). Each worker gets the shared
resources once and the main process is the only writer, so results stay
resumable. Suggested on a 32-thread machine: ``--workers 6``. Bitwise-identical
results across different worker counts are not guaranteed (boosting thread
counts), so keep ``--workers`` fixed within one run directory.

The frozen Gold-test set is only read with ``--evaluate-frozen-test``, which is
refused for a run directory that already holds dev results, so dev inspection can
never leak into test selection. Do not tune anything on those outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PRETRAINING_TRAIN_PATH, TRAIN_PARQUET_PATH, WOLOF_VOCAB_PATH  # noqa: E402
from src.modeling.benchmark_data import load_locked_gold, load_synthetic_pairs  # noqa: E402
from src.modeling.metrics import normalization_metrics  # noqa: E402
from src.modeling.monoise_normalizer import (  # noqa: E402
    MoNoiseConfig,
    load_formal_resources,
    run_condition,
)

CONDITIONS = ("gold", "m1", "m2", "m3", "m4", "m6")
ABLATIONS = {
    "full": dict(use_lookup=True, use_rewrites=True),
    "no_lookup": dict(use_lookup=False, use_rewrites=True),
    "no_rewrites": dict(use_lookup=True, use_rewrites=False),
    "no_lookup_no_rewrites": dict(use_lookup=False, use_rewrites=False),
}
METRIC_COLUMNS = (
    "cer", "wer", "chrf", "exact_match",
    "correction_precision", "correction_recall", "correction_f1", "overcorrection_rate",
    "candidate_recall", "candidate_recall_changed", "mean_candidates",
)
IDENTITY_KEYS = ("synthetic_rows", "keep_bias_grid", "parallel", "news", "vocabulary")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-name", default="dev_v1")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "monoise_benchmark")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--ablations", nargs="+", choices=sorted(ABLATIONS), default=["full", "no_lookup"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--synthetic-rows", type=int, default=3330)
    parser.add_argument("--keep-bias-grid", nargs="+", type=float,
                        default=[-0.6, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5],
                        help="candidate keep-bias values tuned on Gold-dev (dev_v1's -0.2..0.5 grid hit its lower edge)")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="admit datasets with provisional manifests (M6 before review is finalized)")
    parser.add_argument("--evaluate-frozen-test", action="store_true",
                        help="also score the frozen Gold-test set (fresh run directory only)")
    parser.add_argument("--workers", type=int, default=1,
                        help="number of parallel training processes (default 1 = serial)")
    parser.add_argument("--threads-per-worker", type=int, default=None,
                        help="BLAS/OpenMP threads per worker (default: CPU count // workers)")
    parser.add_argument("--parallel", type=Path, default=TRAIN_PARQUET_PATH)
    parser.add_argument("--news", type=Path, default=PRETRAINING_TRAIN_PATH)
    parser.add_argument("--vocabulary", type=Path, default=WOLOF_VOCAB_PATH)
    return parser.parse_args()


def check_availability(args: argparse.Namespace) -> dict[str, str]:
    """Return {condition: reason} for synthetic conditions that can not be loaded."""
    unavailable: dict[str, str] = {}
    for condition in args.conditions:
        if condition == "gold":
            continue
        try:
            load_synthetic_pairs(
                condition, max_rows=args.synthetic_rows, seed=args.seeds[0],
                allow_provisional=args.allow_provisional,
            )
        except (FileNotFoundError, ValueError) as error:
            unavailable[condition] = str(error).splitlines()[0]
    return unavailable


def write_protocol(run_dir: Path, args: argparse.Namespace, used: list[str], vocabulary_types: int) -> None:
    protocol = {
        "run_name": args.run_name,
        "synthetic_rows": args.synthetic_rows,
        "keep_bias_grid": args.keep_bias_grid,
        "parallel": str(args.parallel),
        "news": str(args.news),
        "vocabulary": str(args.vocabulary),
        "formal_sources_used": used,
        "vocabulary_types": vocabulary_types,
        "conditions": args.conditions,
        "ablations": args.ablations,
        "seeds": args.seeds,
        "allow_provisional": args.allow_provisional,
        "evaluate_frozen_test": args.evaluate_frozen_test,
        "last_started_utc": datetime.now(timezone.utc).isoformat(),
    }
    path = run_dir / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        changed = [key for key in IDENTITY_KEYS if previous.get(key) != protocol[key]]
        if changed:
            raise SystemExit(
                f"{path} was created with different {changed}; use a new --run-name instead of "
                "mixing protocols in one directory."
            )
    path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["condition", "ablation"])
    summary = grouped[list(METRIC_COLUMNS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds", grouped.size())
    return summary.reset_index()


_WORKER_RESOURCES = None


def _init_worker(resources) -> None:
    global _WORKER_RESOURCES
    _WORKER_RESOURCES = resources


def _run_task(task: dict) -> dict:
    """Train and evaluate one (condition, ablation, seed); never raises."""
    started = time.perf_counter()
    try:
        _, result = run_condition(
            None if task["condition"] == "gold" else task["condition"],
            _WORKER_RESOURCES,
            seed=task["seed"],
            synthetic_rows=task["synthetic_rows"],
            config=MoNoiseConfig(**ABLATIONS[task["ablation"]]),
            keep_bias_grid=task["keep_bias_grid"],
            allow_provisional=task["allow_provisional"],
            evaluate_test=task["evaluate_test"],
        )
    except Exception:
        return {**task, "error": traceback.format_exc()}
    return {**task, "result": result, "seconds": time.perf_counter() - started}


def execute(tasks: list[dict], resources, workers: int):
    """Yield task outcomes as they finish (serially, or from a process pool)."""
    if workers <= 1:
        _init_worker(resources)
        for task in tasks:
            yield _run_task(task)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(resources,)
    ) as pool:
        futures = [pool.submit(_run_task, task) for task in tasks]
        try:
            for future in as_completed(futures):
                yield future.result()
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            raise


def main() -> int:
    args = parse_args()
    run_dir = args.output_root / args.run_name
    dev_path = run_dir / "dev_metrics.csv"
    test_path = run_dir / "frozen_test_metrics.csv"
    if args.evaluate_frozen_test and (dev_path.exists() or test_path.exists()):
        raise SystemExit(
            f"{run_dir} already holds results. --evaluate-frozen-test is only allowed in a fresh "
            "--run-name, so inspecting dev results can not influence test-set choices."
        )
    if args.evaluate_frozen_test:
        print("WARNING: scoring the frozen Gold-test set. Do not tune anything on these results.")

    (run_dir / "dev_predictions").mkdir(parents=True, exist_ok=True)
    if args.evaluate_frozen_test:
        (run_dir / "frozen_test_predictions").mkdir(exist_ok=True)

    resources, used = load_formal_resources(args.parallel, args.news, args.vocabulary)
    print(f"Formal resources: {len(resources.vocab_list):,} word types from {', '.join(used)}")
    write_protocol(run_dir, args, used, len(resources.vocab_list))

    gold = load_locked_gold()
    dev = gold["dev"]
    identity = normalization_metrics(list(dev["source_text"]), list(dev["source_text"]), list(dev["target_text"]))
    (run_dir / "dev_identity_baseline.json").write_text(
        json.dumps(identity, indent=2), encoding="utf-8"
    )
    print(f"Unchanged-input baseline on Gold-dev: CER {identity['cer']:.4f}, WER {identity['wer']:.4f}")

    unavailable = check_availability(args)
    for condition, reason in unavailable.items():
        print(f"[skip] {condition}: {reason}")

    dev_rows = pd.read_csv(dev_path).to_dict("records") if dev_path.exists() else []
    test_rows: list[dict] = []
    done = {(r["condition"], r["ablation"], int(r["seed"])) for r in dev_rows}
    failures: list[str] = []

    tasks: list[dict] = []
    for seed in args.seeds:
        for condition in args.conditions:
            if condition in unavailable:
                continue
            for ablation in args.ablations:
                if (condition, ablation, seed) in done:
                    print(f"[done] {condition} / {ablation} / seed {seed}")
                    continue
                tasks.append(
                    {
                        "condition": condition, "ablation": ablation, "seed": seed,
                        "synthetic_rows": args.synthetic_rows,
                        "keep_bias_grid": args.keep_bias_grid,
                        "allow_provisional": args.allow_provisional,
                        "evaluate_test": args.evaluate_frozen_test,
                    }
                )
    tasks.sort(key=lambda task: task["condition"] == "gold")  # slow synthetic runs first

    workers = max(1, min(args.workers, len(tasks))) if tasks else 1
    if workers > 1:
        threads = args.threads_per_worker or max(1, (os.cpu_count() or 1) // workers)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = str(threads)  # inherited by the spawned workers
        print(f"Running {len(tasks)} task(s) on {workers} workers ({threads} thread(s) each)")
    elif tasks:
        print(f"Running {len(tasks)} task(s) serially")

    try:
        for index, outcome in enumerate(execute(tasks, resources, workers), start=1):
            condition, ablation, seed = outcome["condition"], outcome["ablation"], outcome["seed"]
            tag = f"[{index}/{len(tasks)}] {condition} / {ablation} / seed {seed}"
            if "error" in outcome:
                failures.append(f"{condition}/{ablation}/seed{seed}")
                print(f"[FAILED] {tag}\n{outcome['error']}")
                continue
            result, elapsed = outcome["result"], outcome["seconds"]
            label = f"{condition}__{ablation}__seed{seed}"
            dev_rows.append(
                {
                    "condition": condition, "ablation": ablation, "seed": seed,
                    "keep_bias": result["keep_bias"], "seconds": round(elapsed, 1),
                    **{key: result["dev"][key] for key in METRIC_COLUMNS},
                }
            )
            pd.DataFrame(
                {
                    "source_id": dev["source_id"], "source_text": dev["source_text"],
                    "target_text": dev["target_text"], "prediction": result["dev_predictions"],
                }
            ).to_csv(run_dir / "dev_predictions" / f"{label}.csv", index=False, encoding="utf-8")
            pd.DataFrame(dev_rows).to_csv(dev_path, index=False, encoding="utf-8")
            print(
                f"[ok] {tag}: CER {result['dev']['cer']:.4f}, F1 {result['dev']['correction_f1']:.4f}, "
                f"recall(changed) {result['dev']['candidate_recall_changed']:.3f} ({elapsed:.0f}s)"
            )
            if args.evaluate_frozen_test:
                test = gold["test"]
                test_rows.append(
                    {
                        "condition": condition, "ablation": ablation, "seed": seed,
                        **{key: result["test"][key] for key in METRIC_COLUMNS},
                    }
                )
                pd.DataFrame(
                    {
                        "source_id": test["source_id"], "source_text": test["source_text"],
                        "target_text": test["target_text"], "prediction": result["test_predictions"],
                    }
                ).to_csv(
                    run_dir / "frozen_test_predictions" / f"{label}.csv", index=False, encoding="utf-8"
                )
                pd.DataFrame(test_rows).to_csv(test_path, index=False, encoding="utf-8")
    except KeyboardInterrupt:
        print("\nInterrupted. Finished runs are saved; rerun the same command to resume.")
        return 130

    if dev_rows:
        summary = summarize(pd.DataFrame(dev_rows))
        summary.to_csv(run_dir / "dev_summary.csv", index=False, encoding="utf-8")
        shown = summary[
            ["condition", "ablation", "seeds", "cer_mean", "cer_std", "correction_f1_mean",
             "overcorrection_rate_mean", "candidate_recall_changed_mean"]
        ].sort_values(["ablation", "cer_mean"])
        print("\nGold-dev summary (mean over seeds; lower CER is better)")
        with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
            print(shown.to_string(index=False))
        print(f"\nUnchanged-input CER: {identity['cer']:.4f}")
    print(f"Results written to {run_dir}")
    if failures:
        print(f"{len(failures)} run(s) failed: {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
