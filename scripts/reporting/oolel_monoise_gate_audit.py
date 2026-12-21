"""Reproduce the dev-only, single-word gate audit. Run as python -m scripts.reporting.oolel_monoise_gate_audit."""
from itertools import product
from math import prod
from pathlib import Path
import argparse
import hashlib
import json
import random

import pandas as pd
from rapidfuzz.distance import Levenshtein

from src.config import M7_RESULTS_DIR
from src.modeling.lexical_audit import align_lexical_blocks
from src.modeling.metrics import normalization_metrics, evaluation_tokens, normalize_for_evaluation as norm

INPUT = M7_RESULTS_DIR / "monoise_phonetic_pilot_v1/expanded_gold_expanded_20261219T185045696385Z/predictions.csv"
OUTPUT = M7_RESULTS_DIR / "oolel_monoise_gate_dev_v1"


def slots(source, output):
    return {b.source_indices[0]: (b.target_indices[0], b.target_text)
            for b in align_lexical_blocks(source, output) if b.lexical_1to1}


def options(source, f5, mono):
    words = norm(source).split()
    f, m = slots(source, f5), slots(source, mono)
    return [dict(i=i, j=m[i][0], keep=words[i], f5=f[i][1], mono=m[i][1],
                 choices=list(dict.fromkeys([words[i], f[i][1], m[i][1]])))
            for i in sorted(f.keys() & m.keys()) if f[i][1] != m[i][1]]


def render(base, positions, replacements):
    words = base.copy()
    for j, value in zip(positions, replacements, strict=True):
        words[j] = value
    return " ".join(words)


class FrozenChooser:
    """Diagnostic only: F5 was trained to rewrite, not to choose letters."""
    def __init__(self):
        from src.annotation.f5_assistant import F5Corrector
        self.net = F5Corrector()

    def choose(self, source, item, choices, seed, extra=None):
        import torch
        choices = list(choices)
        random.Random(seed).shuffle(choices)
        if extra is not None:
            choices.append(extra)  # diagnostic only; keep all existing letters and order fixed
        marked = norm(source).split()
        marked[item["i"]] = "[" + marked[item["i"]] + "]"
        letters = "ABCD"[:len(choices)]
        prompt = [dict(role="system", content="Choose the best spelling of the marked word in this Wolof comment. Preserve meaning, names and mixed French/English. Reply with the option letter only."),
                  dict(role="user", content=" ".join(marked) + "\n" +
                       "\n".join(f"{letter}: {v}" for letter, v in zip(letters, choices)))]
        tok = self.net.tokenizer
        target_ids = [tok.encode(c, add_special_tokens=False) for c in letters]
        assert all(len(ids) == 1 for ids in target_ids)
        tokens = tok(tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True),
                     add_special_tokens=False, return_tensors="pt").to(self.net.model.device)
        with torch.inference_mode():
            logits = self.net.model(**tokens).logits[0, -1, [ids[0] for ids in target_ids]].tolist()
        return [v for _, v in sorted(zip(logits, choices), reverse=True)]


def audit(frame, chooser=None):
    keys = ["split","source_id","source","reference"]
    wide = frame.pivot(index=keys, columns="condition", values="prediction").reset_index()
    if wide[["historical_full","F5"]].isna().any().any() or wide.duplicated(keys[:2]).any():
        raise ValueError("Unpaired predictions")
    rows, edits = [], []
    for r in wide.itertuples():
        s, ref, mono = r.source, r.reference, r.historical_full
        gates = options(s, r.F5, mono)  # reference never used to open gates
        gold = slots(s, ref)
        pos = [e["j"] for e in gates]
        base = norm(mono).split()  # fixed fallback even on complex spans
        def assemble(vals):
            return render(base, pos, vals)
        preds = dict(raw_F5=r.F5, prefer_mono=mono)
        for policy in ["keep","f5"]:
            preds["prefer_"+policy] = assemble(e[policy] for e in gates)
        exact, ranked = [], []
        for e in gates:
            target = gold.get(e["i"], (None, None))[1]
            label = ("UNSCORABLE" if target is None else next(
                (k for k in ("keep","f5","mono") if e[k] == target), "NONE"))
            # Abstain to original if no exact option, including unresolved alignments.
            exact.append(target if label not in ("NONE","UNSCORABLE") else e["keep"])
            rec = dict(split=r.split, source_id=r.source_id, source=s, **e, target=target, label=label)
            if chooser:
                seed = f"2026:{r.source_id}:{e['i']}"
                order = chooser.choose(s, e, e["choices"], seed)
                ranked.append(order[0])
                rec["choice"] = order[0]
                if label == "NONE":
                    extra = chooser.choose(s, e, e["choices"], seed, extra=target)
                    rec["with_gold_first"] = extra[0]
                    rec["with_gold_removed"] = next(v for v in extra if v != target)
                    rec["nearest_available"] = json.dumps([v for v in order if
                        Levenshtein.distance(v,target) == min(Levenshtein.distance(w,target) for w in order)], ensure_ascii=False)
            edits.append(rec)
        if chooser:
            preds["frozen_F5_chooser"] = assemble(ranked)
        preds["oracle_exact_else_keep"] = assemble(exact)
        if prod(len(e["choices"]) for e in gates) > 100_000:
            raise ValueError("Too many combinations for exhaustive oracle")
        variants = [assemble(vals) for vals in product(*(e["choices"] for e in gates))]
        preds["oracle_CER"] = min(variants, key=lambda x: Levenshtein.distance(norm(x), norm(ref)))
        preds["oracle_WER"] = min(variants, key=lambda x: Levenshtein.distance(evaluation_tokens(x), evaluation_tokens(ref)))
        for policy, pred in preds.items():
            rows.append(dict(split=r.split,source_id=r.source_id,source=s,reference=ref,
                             policy=policy,prediction=pred))
    df = pd.DataFrame(rows)
    metrics = [dict(split=k, policy=p, changed=sum(g.source!=g.prediction),
                    **normalization_metrics(g.source.tolist(),g.prediction.tolist(),g.reference.tolist()))
               for (k,p),g in df.groupby(["split","policy"])]
    return pd.DataFrame(edits), df, pd.DataFrame(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-frozen-chooser", action="store_true")
    args = parser.parse_args()
    frame = pd.read_csv(INPUT, keep_default_na=False)
    edits, rows, scores = audit(frame, FrozenChooser() if args.with_frozen_chooser else None)
    folder = OUTPUT / ("frozen_choice" if args.with_frozen_chooser else "oracle")
    folder.mkdir(exist_ok=True, parents=True)
    for name, df in [("disagreements", edits), ("predictions", rows), ("metrics", scores)]:
        df.to_csv(folder / f"{name}.csv", index=False)
    (folder/"manifest.json").write_text(json.dumps(dict(input=INPUT.name, run=INPUT.parent.name,
        input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(), seed=2026,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fallback="expanded historical_full", frozen_choice=args.with_frozen_chooser), indent=2))
    print(pd.crosstab(edits.split,edits.label))
    print(scores[["split","policy","cer","wer","correction_f1","changed"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
