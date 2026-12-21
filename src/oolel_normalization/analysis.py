"""Recompute all scores and review tables without importing a model."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.generation.benchmark_baselines import sha256_file
from .config import read
from .evaluation import score, sentence, ratio


def load_results(out):
    out = Path(out)
    complete = read(out / "completed.json")
    path = out / "predictions.jsonl"
    if (sha256_file(path) != complete["predictions"]
            or sha256_file(out / "manifest.json") != complete["manifest"]):
        raise ValueError("Run modified or incomplete")
    manifest = read(out / "manifest.json")
    with path.open(encoding="utf-8") as f:
        df = pd.DataFrame(sentence(json.loads(line)) for line in f)
    expected = {"B0", *(s["label"] for s in manifest["specs"])}
    for kind in ("informal", "clean"):
        part = df[df.kind == kind]
        if set(part.label) - {"B1"} != expected:
            raise ValueError("Incomplete configurations")
        base = part[part.label == "B0"]
        for _, group in part.groupby("label"):
            if len(group) != manifest["rows"] or not group.source_id.is_unique:
                raise ValueError("Missing or repeated examples")
            for k in ("source_id", "input", "reference"):
                if list(group[k]) != list(base[k]):
                    raise ValueError(f"Unpaired {k}")
    return manifest, df


def summary(df):
    return pd.DataFrame([dict({k: g[k].iloc[0] for k in
                              ("label", "case", "model", "kind", "seed", "shots", "rules")},
                             **score(g)) for _, g in df.groupby(["kind", "label"])])


def bootstrap(df, grouped=False, repeats=2000):
    """Same draws for every configuration, recomputing corpus rates each time."""
    rng = np.random.default_rng(2026)
    groups = {name: g.sort_values("source_id") for name, g in df.groupby("label")}
    base = groups["B0"]
    if grouped:
        videos = base.video.unique()
        if len(videos) < 3:
            raise ValueError("Too few videos for grouped intervals")
        counts = rng.multinomial(len(videos), np.ones(len(videos))/len(videos), size=repeats)
        weights = counts[:, pd.Index(videos).get_indexer(base.video)]
    else:
        weights = rng.multinomial(len(base), np.ones(len(base))/len(base), size=repeats)
    rows = []
    for metric, err, denom in (("cer", "d_output", "char_n"), ("wer", "word_errors", "word_n")):
        d = base[denom].to_numpy()
        errors = {k: g[err].to_numpy() for k, g in groups.items()}
        rates = {k: v.sum()/d.sum() for k, v in errors.items()}
        draws = {k: (weights @ v)/(weights @ d) for k, v in errors.items()}
        for a, b in combinations(groups, 2):
            diff = draws[b]-draws[a]
            low, high = np.quantile(diff, [.025, .975])
            valid = draws[a] > 0
            relative = -diff[valid] / draws[a][valid]
            lo, hi = np.quantile(relative, [.025,.975]) if len(relative) else (None, None)
            delta = rates[b]-rates[a]
            rows.append(dict(reference=a, candidate=b, n=len(base), metric=metric,
                             delta=delta, absolute_gap=abs(delta), lower=low, upper=high,
                             reduction=ratio(-delta, rates[a]), reduction_low=lo, reduction_high=hi,
                             relative_draws=int(valid.sum()), draws=repeats, grouped=grouped))
    return pd.DataFrame(rows)


def profile(df):
    rows = []
    for (label, kind), g in df.groupby(["label", "kind"]):
        for field in ("prompt_s", "tokenize_s", "generate_s", "decode_s", "extract_s", "latency_s",
                      "batch_s", "tokens_s", "input_tokens", "output_tokens", "peak_gpu_mib", "rss_mib"):
            values = g[field].dropna().astype(float)
            if len(values):
                rows.append(dict(label=label, kind=kind, field=field, mean=values.mean(),
                                 median=values.median(), std=values.std(ddof=0), p50=values.quantile(.5),
                                 p95=values.quantile(.95), minimum=values.min(), maximum=values.max()))
    return pd.DataFrame(rows)


def review(df, out):
    """Exact success contrasts and paired factor contrasts. No semantic labels inferred."""
    groups = {k: g.set_index("source_id") for k, g in df.groupby("label")}
    base = groups["B0"]
    wide = base[["input", "reference"]].copy()
    cols, items = [], []
    for key, g in groups.items():
        cols.append(g[["prediction", "cer", "wer", "outcome", "latency_s", "flags"]].add_prefix(key+"_"))
    pd.concat([wide, *cols], axis=1).to_csv(out / "side_by_side.csv")
    for a, b in combinations(groups, 2):
        x, y = groups[a], groups[b]
        if x.model.iat[0] in ("identity", "TNT-M1") or y.model.iat[0] in ("identity", "TNT-M1"):
            continue
        if x.shots.iat[0] and y.shots.iat[0] and x.seed.iat[0] != y.seed.iat[0]:
            continue
        if x.model.iat[0] != y.model.iat[0]:
            if (x.shots.iat[0], x.rules.iat[0]) != (y.shots.iat[0], y.rules.iat[0]):
                continue
            factor = "model"
        elif x.shots.iat[0] == y.shots.iat[0] and x.rules.iat[0] != y.rules.iat[0]:
            factor = "rules"
        elif x.rules.iat[0] == y.rules.iat[0] and x.shots.iat[0] < y.shots.iat[0]:
            factor = "shots"
        else:
            continue
        delta = x.d_output-y.d_output
        for idx in x.index:
            if factor == "model":
                cat = ("both_exact" if x.at[idx,"fully_corrected"] and y.at[idx,"fully_corrected"]
                       else "small_only" if x.at[idx,"fully_corrected"]
                       else "corrector_only" if y.at[idx,"fully_corrected"]
                       else "TNT_only" if "B1" in groups and groups["B1"].at[idx,"fully_corrected"]
                       else "both_fail")
            else:
                cat = factor+("_helps" if delta[idx]>0 else "_hurts" if delta[idx]<0 else "_equal")
            items.append(dict(source_id=idx, category=cat, a=a, b=b, delta=delta[idx],
                              input=x.at[idx,"input"], reference=x.at[idx,"reference"],
                              output_a=x.at[idx,"prediction"], output_b=y.at[idx,"prediction"]))
    if items:
        pd.DataFrame(items).to_csv(out / "contrasts.csv", index=False)


def analyze(out):
    from .visualization import figures
    out = Path(out)
    manifest, df = load_results(out)
    table = summary(df)
    table.to_csv(out / "metrics.csv", index=False)
    means = table.groupby(["kind","case","model","shots","rules"])[
        ["cer","wer","exact_match","correction_f1","overcorrection_rate","modified_rate",
         "improved_rate","degraded_rate","failure_rate","compliance_rate"]].agg(["mean","std","count"])
    means.columns = ["_".join(c) for c in means.columns]
    means.to_csv(out / "seed_summary.csv")
    profile(df).to_csv(out / "profile.csv", index=False)
    df.to_csv(out / "sentences.csv", index=False)
    noisy = df[df.kind == "informal"]
    bootstrap(noisy).to_csv(out / "paired_intervals.csv", index=False)
    review(noisy, out)
    llm = df[df.model.isin(["small","corrector"])]
    fields = ["label","kind","source_id","input","reference","prediction","improvement","flags",
              "numbers_lost","urls_lost"]
    todo = llm[fields].copy()
    for col in ("french", "english", "code_switch", "names", "translation", "hallucination",
                "error_categories", "notes"):
        todo[col] = ""
    if not (out / "manual_review.csv").exists():
        todo.to_csv(out / "manual_review.csv", index=False)
    focus = llm[llm.kind == "informal"]
    queues = {"improvements":focus[focus.improvement>0].nlargest(30,"improvement"),
              "degradations":focus[focus.improvement<0].nsmallest(30,"improvement"),
              "clean_changes":llm[(llm.kind=="clean") & ~llm.unchanged],
              "possible_rewrites":llm[llm.potential_rewrite | ~llm.format_ok]}
    for name, g in queues.items():
        g[fields].to_csv(out / f"{name}.csv", index=False)
    figures(table, df, out / "figures")
    header = f"""# {manifest['phase']} / {manifest['split']} ({manifest['rows']} inputs per panel)

Runtime: {manifest['environment']['runtime']}

Cache hits: {int(llm.cached.sum())}/{len(llm)}. Timing refers to the original measured
batch (see measured_run), not cache read time. Batch >1: latency is amortized.

B1: {'saved TNT-M1 predictions' if 'B1' in set(df.label) else 'unavailable; no approximation'}.
No clean TNT reference. Rates are fractions. Read CER alongside WER and compliance.
Clean rows reuse targets as inputs and never enter ranking. See paired_intervals.csv
for paired 95% exploratory intervals; one video, no population-level inference.
See contrasts.csv when matched pairs exist. Manual review required for language,
names and meaning; length/format flags do not prove hallucination or translation.

"""
    for kind, group in table.groupby("kind"):
        header += f"## {kind}\n\n~~~\n"+group[["label","cer","wer","exact_match","modified_rate",
                "improved","degraded","failure_rate","compliance_rate"]].to_string(index=False)+"\n~~~\n\n"
    for name, group in queues.items():
        header += "## "+name+"\n\n"
        for r in group.head(3).itertuples():
            header += f"- {r.label} / {r.source_id}: {r.input} → {r.prediction} (reference: {r.reference})\n"
        header += "\n"
    (out / "report.md").write_text(header, encoding="utf-8")
    return table
