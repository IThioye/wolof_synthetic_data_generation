"""Dev-only comparison: the same independent MoNoise recipe with 142 vs 245 Gold pairs."""
import json

import pandas as pd

from scripts.reporting.oolel_format_diagnostic import relaxed
from src.config import ANNOTATIONS_DIR, GOLD_SPLIT_MANIFEST_PATH, PROJECT_ROOT
from src.modeling import monoise_phonetic_pilot as pilot
from src.modeling.benchmark_data import load_gold_split, require_no_held_out_leakage
from src.modeling.metrics import generation_metrics, normalization_metrics


def prepare():
    resources, synthetic, original, dev, _, manifest = pilot.prepare_inputs()
    directory = ANNOTATIONS_DIR / "extensions/oolel_assisted_train_v1"
    path = directory / "gold_train.csv"
    ext = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    locked = json.loads(GOLD_SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))["splits"]
    if (pilot.sha(path) != ext["gold_train_sha256"] or
            ext["frozen_split_sha256"] != {k: v["sha256"] for k, v in locked.items()}):
        raise ValueError("Gold extension does not match the frozen splits")
    expanded = load_gold_split(path, "train")
    if (len(expanded) != 245 or len(original) != 142 or not expanded.iloc[:142].equals(original)
            or not expanded.source_id.is_unique or set(expanded.video_url) != set(original.video_url)
            or not pd.read_csv(path).status.eq("keep").all()):
        raise ValueError("Unexpected expanded Gold cohort")
    require_no_held_out_leakage(expanded, dev)
    clean = dev.assign(source_text=dev.target_text)
    return resources, synthetic, {"original": original, "expanded": expanded}, dev, clean, {
        **manifest, "extended_file_sha256": pilot.sha(path),
        "clean_panel": "same 30 Gold-dev references supplied as input; not the historical formal clean panel",
    }


def score_panel(group):
    source, pred, ref = (group[k].tolist() for k in ("source", "prediction", "reference"))
    strict = normalization_metrics(source, pred, ref)
    folded = generation_metrics(list(map(relaxed, pred)), list(map(relaxed, ref)))
    return {**strict, "relaxed_cer": folded["cer"], "relaxed_wer": folded["wer"],
            "sentences_changed": sum(s != p for s, p in zip(source, pred)), "rows": len(group)}


def frozen_f5(dev, clean):
    from src.annotation.f5_assistant import STUDY, ADAPTER, STEP
    folder = PROJECT_ROOT / "results/oolel_normalization/gold_adaptation_v1" / STUDY / "F5"
    meta = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
    path = folder / "predictions.jsonl"
    if (meta["adapter_digest"] != ADAPTER or meta["step"] != STEP
            or pilot.sha(path) != meta["predictions"]):
        raise ValueError("Unexpected F5 selection or predictions")
    df = pd.read_json(path, lines=True, convert_dates=False)
    parts = []
    for kind, split, panel in [("informal", "gold_dev", dev), ("clean", "clean_dev", clean)]:
        rows = df.loc[df.kind.eq(kind)].set_index("source_id", verify_integrity=True)
        if set(rows.index) != set(panel.source_id):
            raise ValueError("Unpaired dev IDs")
        rows = rows.loc[panel.source_id]
        if rows.input.tolist() != panel.source_text.tolist() or rows.reference.tolist() != panel.target_text.tolist():
            raise ValueError("Dev inputs/references differ between systems")
        parts.append(rows.reset_index().rename(columns={"input":"source"})
                     [["source_id","source","reference","prediction"]].assign(condition="F5", split=split))
    return pd.concat(parts, ignore_index=True)


def run(prepared, arm, threads=4):
    resources, synthetic, cohorts, dev, clean, manifest = prepared
    baseline = frozen_f5(dev, clean)  # pairing check before the expensive fit
    model = pilot.fit_ranker(resources, synthetic, cohorts[arm], threads)
    _, predictions, words, word_summary = pilot.score_ranker(
        model, pilot.LexicalShortlist(resources), dev, clean, threads)
    rows = pd.concat([predictions, baseline], ignore_index=True)
    scores = pd.DataFrame([dict(condition=condition, split=split, **score_panel(group))
                           for (condition, split), group in rows.groupby(["condition","split"])])
    folder = pilot.save_run("expanded_gold_" + arm, {
        **manifest, "training_arm": arm, "fit_gold_rows": len(cohorts[arm]),
        "fit_gold_sha256": pilot.frame_fingerprint(cohorts[arm]), "f5_comparator_only": True,
    }, {"metrics": scores, "predictions": rows, "lexical_decisions": words,
        "lexical_summary": word_summary})
    return folder, scores
