"""Offline paired annotation caches and reproducible export (never fit models in Flask)."""
import csv
import json
from pathlib import Path

from .oolel_assistance import (
    SUGGESTION_FIELDS, _read_csv, clean_annotation_suggestion, load_suggestion_cache,
    text_sha256, validate_suggestion_for_comment,
)
from .f5_assistant import ADAPTER, MODEL

CAMPAIGN = "f5_monoise_review_v1"
RUN = "expanded_gold_expanded_20261219T185045696385Z"
MONO = "MoNoise/historical_full-expanded245"
EXTRA = ("f5_raw", "mono_raw", "mono_sentence", "mono_revision")


def _csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def pair_caches(folder):
    f5 = load_suggestion_cache(folder / "oolel_suggestions.csv")
    mono = load_suggestion_cache(folder / "monoise_suggestions.csv")
    rows = []
    for candidate in _read_csv(folder / "oolel_candidates.csv"):
        sid, source = int(candidate["source_index"]), candidate["comment"]
        if sid not in f5 or sid not in mono:
            continue
        a, b = f5[sid], mono[sid]
        if (a["model_id"], a["requested_revision"], b["model_id"]) != (MODEL, ADAPTER, MONO):
            raise ValueError(f"Wrong model in paired cache for source {sid}")
        if candidate["comment_sha256"] != text_sha256(source):
            raise ValueError(f"Stale candidate hash for source {sid}")
        fa, mb = (validate_suggestion_for_comment(r, source) for r in (a, b))
        clean_f, clean_m = map(clean_annotation_suggestion, (fa, mb))
        if clean_f and clean_m:
            rows.append(dict(a, suggestion=clean_f, f5_raw=fa, mono_raw=mb,
                             mono_sentence=clean_m, mono_revision=b["requested_revision"]))
    path = folder / "paired_suggestions.csv"
    _csv(path, (*SUGGESTION_FIELDS, *EXTRA), rows)
    return path, len(rows)


class ExpandedMoNoise:
    model_id = MONO
    system_prompt = ""  # deterministic ranker, no language-model prompt
    max_new_tokens = 0

    def __init__(self):
        import joblib
        import pandas as pd
        from threadpoolctl import threadpool_limits
        from src.config import CHECKPOINTS_DIR
        from src.modeling import monoise_expanded_gold as experiment
        from src.modeling import monoise_phonetic_pilot as pilot

        archive = pilot.RESULTS / RUN
        manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
        folder = CHECKPOINTS_DIR / "annotation" / RUN
        folder.mkdir(parents=True, exist_ok=True)
        path, receipt = folder / "full.joblib", folder / "full.sha256"
        if not receipt.exists():
            print("Preparing the expanded MoNoise CPU ranker (one-time fit).", flush=True)
            resources, synthetic, cohorts, _, _, _ = experiment.prepare()
            if (pilot.frame_fingerprint(cohorts["expanded"]) != manifest["fit_gold_sha256"]
                    or pilot.frame_fingerprint(synthetic) != manifest["m4_sample_sha256"]):
                raise ValueError("MoNoise training cohorts differ from the benchmark")
            model = pilot.fit_ranker(resources, synthetic, cohorts["expanded"])
            panel = pd.read_csv(archive / "predictions.csv", keep_default_na=False)
            panel = panel.loc[panel.condition.eq("historical_full")]
            with threadpool_limits(limits=4):
                if len(panel) != 60 or any(model.normalize(r.source) != r.prediction for r in panel.itertuples()):
                    raise ValueError("Refitted MoNoise does not reproduce the archived dev predictions")
            tmp = path.with_suffix(".tmp")
            joblib.dump(model, tmp, compress=1)
            tmp.replace(path)
            receipt.write_text(pilot.sha(path), encoding="ascii")
            self.model = model
        else:
            if pilot.sha(path) != receipt.read_text(encoding="ascii"):
                raise ValueError("Local MoNoise artifact checksum mismatch")
            self.model = joblib.load(path)  # only this locally fitted artifact
        self.revision = receipt.read_text(encoding="ascii")

    def correct(self, text):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            return self.model.normalize(text)


def export_reviews(folder):
    """Rebuild from latest human decisions; no dependency on UI clicks or fragile sidecar writes."""
    from scripts.reporting.oolel_monoise_gate_audit import slots, options
    paired = load_suggestion_cache(folder / "paired_suggestions.csv")
    latest = {int(r["source_index"]): r for r in _read_csv(folder / "gold_annotations.csv")}
    examples, labels = [], []
    for sid, row in latest.items():
        if row["status"] != "keep":
            continue
        source, human = row["comment"], row["manual_formal_wolof"]
        pair = paired[sid]
        shown = validate_suggestion_for_comment(pair, source)
        if shown != row["auto_suggestion"] or not human.strip():
            raise ValueError(f"Stale draft or missing reference for source {sid}")
        info = dict(source_index=sid, video_url=row["video_url"], source=source,
                    human=human, f5_raw=pair["f5_raw"], mono_raw=pair["mono_raw"],
                    f5_display=shown, mono_display=pair["mono_sentence"],
                    f5_revision=pair["requested_revision"], mono_revision=pair["mono_revision"])
        tokens = json.loads(row["token_corrections_json"])
        info["wizard_choices_json"] = json.dumps(tokens[0].get("paired_choices", []) if tokens else [],
                                                ensure_ascii=False)
        examples.append(info)
        gold = slots(source, human)
        for gate in options(source, info["f5_raw"], info["mono_raw"]):
            target = gold.get(gate["i"], (None, None))[1]
            label = ("UNSCORABLE" if target is None else next(
                (k for k in ("keep","f5","mono") if gate[k] == target), "NONE"))
            labels.append(dict(source_index=sid, source_token_index=gate["i"], keep=gate["keep"],
                               f5=gate["f5"], mono=gate["mono"], human_word=target,label=label.upper()))
    _csv(folder/"gate_reviewed_sentences.csv", ("source_index","video_url","source","human",
         "f5_raw","mono_raw","f5_display","mono_display","f5_revision","mono_revision","wizard_choices_json"), examples)
    _csv(folder/"gate_disagreements.csv", ("source_index","source_token_index","keep","f5",
         "mono","human_word","label"), labels)
    return len(examples), len(labels)
