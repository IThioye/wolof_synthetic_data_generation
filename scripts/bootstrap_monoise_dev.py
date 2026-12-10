"""Paired bootstrap over dev sentences for a MoNoise benchmark run (dev only)."""
from __future__ import annotations

import argparse
import csv
import random
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def read_predictions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="dev_v3")
    parser.add_argument("--results-root", type=Path, default=REPO / "results" / "monoise_benchmark")
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Pairs 'a:b' (system names like m4_full, identity). Default: a standard set.",
    )
    args = parser.parse_args()

    run_dir = args.results_root / args.run
    pred_dir = run_dir / "dev_predictions"
    files = sorted(pred_dir.glob("*__seed*.csv"))
    if not files:
        raise SystemExit(f"No predictions in {pred_dir}")

    first = read_predictions(files[0])
    refs = [norm(r["target_text"]) for r in first]
    sources = [norm(r["source_text"]) for r in first]
    n = len(refs)
    lengths = [len(r) for r in refs]

    def edits(predictions: list[str]) -> list[int]:
        return [levenshtein(norm(p), r) for p, r in zip(predictions, refs)]

    systems: dict[str, list[float]] = {"identity": [float(e) for e in edits(sources)]}
    grouped: dict[str, list[list[int]]] = {}
    for path in files:
        condition, ablation, _ = path.stem.split("__")
        rows = read_predictions(path)
        if [norm(r["target_text"]) for r in rows] != refs:
            raise SystemExit(f"Reference mismatch in {path.name}")
        grouped.setdefault(f"{condition}_{ablation}", []).append(edits([r["prediction"] for r in rows]))
    for name, per_seed in grouped.items():
        systems[name] = [sum(col) / len(col) for col in zip(*per_seed)]

    def cer(per_sentence: list[float], idx: list[int]) -> float:
        return sum(per_sentence[i] for i in idx) / sum(lengths[i] for i in idx)

    everyone = list(range(n))
    rng = random.Random(args.seed)
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(args.resamples)]

    print(f"run={args.run} sentences={n} reference_chars={sum(lengths)} resamples={args.resamples}")
    print("(per-sentence edits are averaged over seeds; CIs reflect dev-sentence sampling)\n")
    for name, values in sorted(systems.items()):
        print(f"{name:18s} CER {cer(values, everyone):.4f}")

    if args.pairs:
        pairs = [tuple(p.split(":")) for p in args.pairs]
    else:
        names = set(systems)
        pairs = [(f"{m}_full", "identity") for m in ("gold", "m1", "m2", "m3", "m4")]
        pairs += [(f"{m}_full", "gold_full") for m in ("m1", "m2", "m3", "m4")]
        pairs += [("m4_full", "m1_full"), ("m4_full", "m3_full"), ("m3_full", "m1_full"), ("m2_full", "m1_full")]
        pairs += [(f"{m}_no_lookup", "gold_no_lookup") for m in ("m1", "m2", "m3", "m4")]
        pairs += [(f"{m}_full", f"{m}_no_lookup") for m in ("gold", "m1", "m2", "m3", "m4")]
        pairs = [p for p in pairs if p[0] in names and p[1] in names]

    print("\nCER difference a - b (negative = a better)")
    for a, b in pairs:
        diffs = sorted(cer(systems[a], s) - cer(systems[b], s) for s in samples)
        point = cer(systems[a], everyone) - cer(systems[b], everyone)
        lo = diffs[int(0.025 * len(diffs))]
        hi = diffs[int(0.975 * len(diffs))]
        p_better = sum(d < 0 for d in diffs) / len(diffs)
        print(f"{a:16s} - {b:16s}: {point:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(a better)={p_better:.3f}")


if __name__ == "__main__":
    main()
