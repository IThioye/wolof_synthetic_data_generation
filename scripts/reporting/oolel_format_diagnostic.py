"""Read-only dev diagnostic. Never use these scores for model selection."""
import argparse
from pathlib import Path
import re

import pandas as pd

from src.modeling.metrics import generation_metrics, normalize_for_evaluation
from src.oolel_normalization.analysis import load_results


def relaxed(text):
    # Match the exploratory Phase 0 check. Keep accents, hyphens and apostrophes.
    return normalize_for_evaluation(re.sub(r"[.,!?;:…]+", "", text.casefold()))


def compare(*runs):
    records = []
    baseline = None
    for path in runs:
        manifest, data = load_results(path)
        if manifest["split"] != "dev":
            raise ValueError("This diagnostic is for development runs only")
        cohort = (manifest["dataset"], manifest["environment"],
                  data.loc[data.label == "B0", ["kind", "source_id", "input", "reference"]].values.tolist())
        if baseline is not None and cohort != baseline:
            raise ValueError("Cannot compare different cohorts or runtimes")
        baseline = cohort
        for (kind, label), g in data.groupby(["kind", "label"]):
            pred, ref = g.prediction.tolist(), g.reference.tolist()
            strict = generation_metrics(pred, ref)
            diagnostic = generation_metrics(list(map(relaxed, pred)), list(map(relaxed, ref)))
            records.append(dict(run=manifest["run_id"], kind=kind, case=g.case.iloc[0],
                                label=label, n=len(g), cer=strict["cer"], wer=strict["wer"],
                                exact=strict["exact_match"], relaxed_cer=diagnostic["cer"],
                                relaxed_wer=diagnostic["wer"], relaxed_exact=diagnostic["exact_match"]))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(compare(*args.runs).round(4).to_string(index=False))
