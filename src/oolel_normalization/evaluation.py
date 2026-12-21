"""M7-compatible metrics with sentence-level and preservation diagnostics."""
from collections import Counter
import re

import numpy as np
import pandas as pd

from src.config import M7_RUNS_DIR
from src.modeling.metrics import (normalize_for_evaluation as norm, evaluation_tokens,
                                   levenshtein_distance as distance, normalization_metrics)
from .config import TNT, read


def tnt(frame, split):
    selection = read(TNT / "selections/m1.json")
    if (selection["selection_split"], selection["selection_metric"]) != ("gold_dev", "cer"):
        raise ValueError("Unexpected TNT selection")
    tail = selection["selected_run_manifest"].replace("\\", "/").split("/m7_seq2seq/")[-1]
    path = ((M7_RUNS_DIR / tail).with_name("dev_predictions.csv") if split == "dev"
            else TNT / "frozen_test/m1/test_predictions.csv")
    if not path.exists():
        return None
    data = pd.read_csv(path, keep_default_na=False).set_index("source_id")
    if not data.index.is_unique or set(data.index) != set(frame.source_id):
        raise ValueError("Incompatible TNT sentence IDs")
    data = data.loc[frame.source_id]
    if list(data.source_text) != list(frame.source_text) or list(data.reference) != list(frame.target_text):
        raise ValueError("Incompatible TNT inputs or references")
    metrics = normalization_metrics(list(frame.source_text), list(data.prediction), list(frame.target_text))
    saved = selection["development_metrics"] if split == "dev" else read(path.with_name("test_metrics.json"))["metrics"]
    for name in ("cer", "wer", "exact_match"):
        if not np.isclose(metrics[name], saved[name]):
            raise ValueError(f"TNT {name} mismatch")
    return list(data.prediction)


def ratio(a, b):
    return a/b if b else None


def sentence(row):
    x, y, ref = map(norm, (row["input"], row["prediction"], row["reference"]))
    before, after = distance(x, ref), distance(y, ref)
    words = evaluation_tokens(ref)
    we = distance(evaluation_tokens(y), words)
    flags = row.get("flags", [])
    out = dict(d_input=before, d_output=after, improvement=before-after,
               outcome="improved" if before > after else "degraded" if after > before else "equal",
               fully_corrected=after == 0, char_n=len(ref), word_n=len(words), word_errors=we,
               cer=after/max(1, len(ref)), wer=we/max(1, len(words)), unchanged=x == y,
               change_distance=distance(x, y)/max(1, len(x)), format_ok=not flags,
               failed=bool(set(flags) & {"empty", "malformed_tags", "truncated"}),
               potential_rewrite=len(y) > 2*len(x) or "possible_echo" in flags)
    for name, regex in (("numbers", r"\d+(?:[.,:/-]\d+)*"), ("urls", r"https?://[^\s]+")):
        original = Counter(re.findall(regex, x))
        out[name+"_present"] = sum(original.values())
        out[name+"_lost"] = sum((original-Counter(re.findall(regex, y))).values())
    return dict(row, **out)


def score(df):
    src, pred, ref = (list(df[k]) for k in ("input", "prediction", "reference"))
    m = normalization_metrics(src, pred, ref)
    base = normalization_metrics(src, src, ref)
    p, r = m["correction_precision"], m["correction_recall"]
    up, down = int((df.improvement > 0).sum()), int((df.improvement < 0).sum())
    n = len(df)
    m.update(f05=ratio(1.25*p*r, .25*p+r) or 0., improved=up, degraded=down, equal=n-up-down,
             fully_corrected=int(df.fully_corrected.sum()), improved_rate=up/n, degraded_rate=down/n,
             equal_rate=(n-up-down)/n, net_improvement=(up-down)/n, help_harm=ratio(up, down),
             unchanged_rate=df.unchanged.mean(), modified_rate=1-df.unchanged.mean(),
             mean_change_distance=df.change_distance.mean(), failure_rate=df.failed.mean(),
             truncation_rate=df.truncated.mean(), compliance_rate=df.format_ok.mean(),
             unnecessary_edit_blocks=m["correction_fp"] if df.kind.iloc[0] == "clean" else None,
             introduced_char_edits=int(df.d_output.sum()) if df.kind.iloc[0] == "clean" else None)
    for name in ("cer", "wer"):
        m[name+"_reduction"] = ratio(base[name]-m[name], base[name])
    for name in ("numbers", "urls"):
        m[name+"_loss_rate"] = ratio(df[name+"_lost"].sum(), df[name+"_present"].sum())
    return m
