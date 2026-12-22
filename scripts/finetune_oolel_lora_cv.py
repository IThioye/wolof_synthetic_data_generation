"""Leave-one-video-out LoRA fine-tuning of Oolel-Corrector on the human-reviewed campaign pool.

Pool = locked Gold-train + every ``keep`` row of the campaigns under
``data/annotations/campaigns`` (the same pool and fold order as
``scripts/run_monoise_campaign_cv.py``, so numbers are directly comparable). Each fold holds out one
video, fine-tunes a fresh LoRA adapter on the other videos (optionally after a synthetic stage such
as M4), decodes the held-out video greedily and scores it. Frozen Gold dev/test rows are read
only for overlap audits, never for fitting or selection.

No epoch count or learning rate is selected on the held-out fold: the recipe is fixed up front.
``--epochs 0`` skips training and scores the unmodified Oolel-Corrector (zero-shot baseline).

Results go to ``results/oolel_lora_cv/<run-name>/`` and the run is resumable. See
``docs/oolel_lora_finetuning.md`` for the full guide.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotation.oolel_assistance import (  # noqa: E402
    BASELINE_PROMPT_V1, OOLEL_MODEL_ID, OOLEL_REVISION, parse_oolel_output,
)
from src.modeling.benchmark_data import load_synthetic_pairs, require_no_held_out_leakage  # noqa: E402
from src.modeling.campaign_pool import load_pool  # noqa: E402
from src.modeling.metrics import normalization_metrics  # noqa: E402

RESULT_FILE = "job_results.jsonl"
METRIC_COLUMNS = ("cer", "wer", "chrf", "exact_match", "correction_precision", "correction_recall",
                  "correction_f1", "overcorrection_rate")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", default="lora_v1")
    p.add_argument("--output-root", type=Path, default=ROOT / "results" / "oolel_lora_cv")
    p.add_argument("--fractions", nargs="+", type=float, default=[1.0],
                   help="share of each fold's gold training rows used (same sampling as the MoNoise runs)")
    p.add_argument("--seeds", nargs="+", type=int, default=[2026])
    p.add_argument("--synthetic", nargs="+", default=["none"],
                   help="optional stage 1 before the gold stage: none, m1, m4 or a mix such as m1+m4")
    p.add_argument("--synthetic-rows", type=int, default=3330)
    p.add_argument("--epochs", type=int, default=3, help="gold-stage epochs; 0 = zero-shot baseline, no training")
    p.add_argument("--syn-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--syn-lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=384, help="training examples longer than this are skipped")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--grad-checkpointing", action="store_true", help="save GPU memory at some speed cost")
    p.add_argument("--max-folds", type=int, default=None, help="smoke test: only the first N folds")
    p.add_argument("--only-videos", nargs="+", default=None,
                   help="only these held-out videos (11-character ids or full URLs)")
    p.add_argument("--model-revision", default=OOLEL_REVISION)
    p.add_argument("--local-files-only", action="store_true",
                   help="never contact the Hugging Face Hub; the pinned snapshot must already be cached")
    p.add_argument("--save-adapters", action="store_true")
    p.add_argument("--inspect", action="store_true",
                   help="load only the tokenizer, print how examples are built and token statistics, then stop")
    p.add_argument("--aggregate-only", action="store_true", help="rebuild summaries from saved jobs")
    return p.parse_args()


# ----------------------------------------------------------------------------- model
def load_tokenizer(args, weights: bool = True):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    patterns = ("*.json", "*.jinja", "*.txt", "*.model") + (("*.safetensors",) if weights else ())
    path = snapshot_download(
        OOLEL_MODEL_ID, revision=args.model_revision, local_files_only=args.local_files_only,
        allow_patterns=patterns,
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if not tok.chat_template:
        raise ValueError("The tokenizer has no chat template; refusing to build prompts by hand")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, path


def load_base(path, device):
    import torch
    from transformers import AutoModelForCausalLM

    if device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
        print("WARNING: bf16 is unavailable, training in float32 (slow, needs far more memory).", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=dtype)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=dtype)
    return model.to(device)


def end_ids(tok) -> tuple[int, list[int]]:
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end == tok.unk_token_id:
        raise ValueError("Tokenizer has no <|im_end|> token; this script expects the ChatML format")
    return im_end, sorted({im_end, tok.eos_token_id} - {None})


# ----------------------------------------------------------------------------- data
def prompt_text(tok, source: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": BASELINE_PROMPT_V1}, {"role": "user", "content": source}],
        tokenize=False, add_generation_prompt=True,
    )


def make_example(tok, source: str, target: str, max_len: int):
    im_end, _ = end_ids(tok)
    prompt = tok(prompt_text(tok, source), add_special_tokens=False)["input_ids"]
    answer = tok(f"<CORRECTION>{target}</CORRECTION>", add_special_tokens=False)["input_ids"] + [im_end]
    if len(prompt) + len(answer) > max_len:
        return None
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def build_examples(tok, frame: pd.DataFrame, max_len: int):
    examples = [make_example(tok, s, t, max_len) for s, t in zip(frame["source_text"], frame["target_text"])]
    kept = [e for e in examples if e is not None]
    return kept, len(examples) - len(kept)


def build_synthetic(spec: str, seed: int, rows: int) -> pd.DataFrame | None:
    if spec == "none":
        return None
    parts = spec.split("+")
    return pd.concat([load_synthetic_pairs(m, max_rows=rows // len(parts), seed=seed) for m in parts],
                     ignore_index=True)


def collate(batch, pad_id, device):
    import torch

    width = max(len(item["input_ids"]) for item in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, item in enumerate(batch):
        n = len(item["input_ids"])
        ids[row, :n] = torch.tensor(item["input_ids"])
        labels[row, :n] = torch.tensor(item["labels"])
        mask[row, :n] = 1
    return ids.to(device), mask.to(device), labels.to(device)


# ----------------------------------------------------------------------------- training / decoding
def train_stage(model, tok, examples, *, epochs, lr, batch_size, seed, device, label):
    import torch

    steps_per_epoch = math.ceil(len(examples) / batch_size)
    total = steps_per_epoch * epochs
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warmup = max(1, int(0.05 * total))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    rng = random.Random(seed)
    model.train()
    model.config.use_cache = False
    started, step, history, padded_tokens = time.time(), 0, [], 0
    for epoch in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        running = []
        for start in range(0, len(order), batch_size):
            ids, mask, labels = collate([examples[i] for i in order[start:start + batch_size]], tok.pad_token_id, device)
            padded_tokens += ids.numel()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            running.append(float(loss))
            if step % 10 == 0 or step == total:
                elapsed = time.time() - started
                print(f"    {label} epoch {epoch + 1}/{epochs} step {step}/{total} loss {np.mean(running[-10:]):.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} elapsed {elapsed:.0f}s ETA {elapsed / step * (total - step):.0f}s "
                      f"| {padded_tokens / step:.0f} padded tokens/step"
                      + (f", peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""),
                      flush=True)
        history.append(round(float(np.mean(running)), 4))
    return history


def generate(model, tok, sources, *, batch_size, max_new_tokens, repetition_penalty, device, label):
    import torch

    _, stop_ids = end_ids(tok)
    model.eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    order = sorted(range(len(sources)), key=lambda i: -len(sources[i]))
    outputs = [None] * len(sources)
    started = time.time()
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        prompts = [prompt_text(tok, sources[i]) for i in chunk]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            generated = model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
            )
        width = inputs["input_ids"].shape[1]
        for index, sequence in zip(chunk, generated[:, width:].tolist()):
            end = next((k for k, t in enumerate(sequence) if t in stop_ids), None)
            body = sequence if end is None else sequence[:end]
            outputs[index] = (tok.decode(body, skip_special_tokens=True), end is None)
        done = min(start + batch_size, len(order))
        print(f"    {label} decoded {done}/{len(order)} ({time.time() - started:.0f}s)", flush=True)
    return outputs


def finish_predictions(sources, decoded):
    """Parse <CORRECTION> output; empty or truncated generations fall back to the unchanged source."""
    predictions, fallbacks, truncated = [], 0, 0
    for source, (raw, cut_off) in zip(sources, decoded):
        text = parse_oolel_output(raw) if raw.strip() else ""
        truncated += int(cut_off)
        if not text or cut_off:
            fallbacks += 1
            text = source
        predictions.append(text)
    return predictions, fallbacks, truncated


# ----------------------------------------------------------------------------- jobs
def select_training_rows(pool, job):
    train = pool[~pool["video_url"].eq(job["video"])]
    if job["fraction"] < 1.0:
        keep = max(2, round(job["fraction"] * len(train)))
        picked = random.Random(job["seed"] * 1009 + job["fold"]).sample(range(len(train)), keep)
        train = train.iloc[sorted(picked)]
    return train.reset_index(drop=True)


def run_job(job, pool, tok, model_path, args, device, run_dir):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    started = time.time()
    test = pool[pool["video_url"].eq(job["video"])].reset_index(drop=True)
    train = select_training_rows(pool, job)
    synthetic = build_synthetic(job["synthetic"], job["seed"], args.synthetic_rows)
    if synthetic is not None:
        require_no_held_out_leakage(synthetic, test)
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])

    load_began = time.time()
    model = load_base(model_path, device)
    load_seconds = time.time() - load_began
    first = next(model.parameters())
    print(f"    base model: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, dtype {first.dtype}, "
          f"device {first.device}, attention {getattr(model.config, '_attn_implementation', '?')}"
          + (f", GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""), flush=True)
    log = {"gold_epoch_loss": [], "synthetic_epoch_loss": [], "skipped_long_examples": 0}
    train_seconds = stage1_seconds = gold_seconds = 0.0
    use_stage1 = synthetic is not None and args.syn_epochs > 0
    if args.epochs > 0 or use_stage1:
        # Stage 1 sees only synthetic data, so it is identical for every fold and gold fraction of a
        # (stage-1 spec, seed): train it once, keep the adapter, and start each fold from that copy.
        stage_dir = run_dir / "stage1" / f"{job['synthetic']}_s{job['seed']}"
        stage_meta = stage_dir / "stage1.json"
        reuse_stage1 = use_stage1 and stage_meta.is_file()
        if reuse_stage1:
            model = PeftModel.from_pretrained(model, str(stage_dir), is_trainable=True)
            log["synthetic_epoch_loss"] = json.loads(stage_meta.read_text(encoding="utf-8"))["synthetic_epoch_loss"]
            log["stage1_reused"] = True
            print(f"    stage1 adapter reused from {stage_dir}", flush=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                target_modules="all-linear", task_type="CAUSAL_LM"))
        if args.grad_checkpointing:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log["trainable_parameters"] = trainable
        began = time.time()
        if use_stage1 and not reuse_stage1:
            examples, skipped = build_examples(tok, synthetic, args.max_seq_len)
            log["skipped_long_examples"] += skipped
            stage_began = time.time()
            log["synthetic_epoch_loss"] = train_stage(
                model, tok, examples, epochs=args.syn_epochs, lr=args.syn_lr, batch_size=args.batch_size,
                seed=job["seed"], device=device, label="stage1")
            stage1_seconds = time.time() - stage_began
            temporary = stage_dir.with_name(stage_dir.name + ".tmp")
            shutil.rmtree(temporary, ignore_errors=True)
            model.save_pretrained(str(temporary))
            (temporary / "stage1.json").write_text(
                json.dumps({"synthetic_epoch_loss": log["synthetic_epoch_loss"]}), encoding="utf-8")
            shutil.rmtree(stage_dir, ignore_errors=True)
            temporary.replace(stage_dir)
        if args.epochs > 0:
            examples, skipped = build_examples(tok, train, args.max_seq_len)
            log["skipped_long_examples"] += skipped
            gold_began = time.time()
            log["gold_epoch_loss"] = train_stage(
                model, tok, examples, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                seed=job["seed"], device=device, label="gold")
            gold_seconds = time.time() - gold_began
        train_seconds = time.time() - began
        if args.save_adapters:
            tag = f"{job['synthetic']}_f{job['fraction']}_s{job['seed']}_{job['video'].rsplit('=', 1)[-1]}"
            model.save_pretrained(str(run_dir / "adapters" / tag))

    sources = test["source_text"].tolist()
    decode_began = time.time()
    decoded = generate(model, tok, sources, batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens,
                       repetition_penalty=args.repetition_penalty, device=device, label="eval")
    decode_seconds = time.time() - decode_began
    predictions, fallbacks, truncated = finish_predictions(sources, decoded)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        **job, "train_rows": len(train), "synthetic_rows": 0 if synthetic is None else len(synthetic),
        "test_rows": len(test), "test_source_ids": test["source_id"].tolist(), "predictions": predictions,
        "raw_outputs": [raw for raw, _ in decoded], "fallback_rows": fallbacks, "truncated_rows": truncated,
        "load_seconds": round(load_seconds, 1), "stage1_seconds": round(stage1_seconds, 1),
        "gold_seconds": round(gold_seconds, 1), "decode_seconds": round(decode_seconds, 1),
        "train_seconds": round(train_seconds, 1), "total_seconds": round(time.time() - started, 1), **log,
    }


# ----------------------------------------------------------------------------- aggregation
def load_results(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def job_key(job) -> tuple:
    return (job["synthetic"], job["fraction"], job["seed"], job["fold"])


def ensure_resume_protocol(run_dir, protocol, pool):
    """Never reuse a fold trained with different data, recipe, or implementation."""
    from scripts.prepare_oolel_lora import pool_snapshot, sha256

    ignored = {"run_name", "output_root", "model_path", "started_utc", "torch", "pool_rows", "videos",
               "local_files_only", "inspect", "aggregate_only", "max_folds", "only_videos"}
    recipe = {k: v for k, v in protocol.items() if k not in ignored}
    snapshot = pool_snapshot(pool)
    # Normalize Git checkout line endings, not data/model checksums.
    implementation = {name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                      for name in (
        "scripts/finetune_oolel_lora_cv.py", "scripts/prepare_oolel_lora.py", "src/modeling/campaign_pool.py",
        "src/modeling/benchmark_data.py", "src/modeling/metrics.py",
        "src/annotation/oolel_assistance.py")}
    # Check synthetic inputs as well as the human pool (without changing either).
    from src.modeling.benchmark_data import METHOD_PATHS
    resources = {}
    for spec in protocol["synthetic"]:
        if spec != "none":
            for method in spec.split("+"):
                resources[method] = sha256(METHOD_PATHS[method])
    fingerprint = hashlib.sha256(json.dumps(
        dict(recipe=recipe, pool=snapshot, implementation=implementation, synthetic=resources),
        sort_keys=True).encode()).hexdigest()
    path = run_dir / "protocol.json"
    if (run_dir / RESULT_FILE).is_file():
        previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if previous.get("resume_fingerprint") != fingerprint:
            raise ValueError("Run data/configuration/implementation changed or legacy run lacks a fingerprint. "
                             "Use a NEW --run-name; existing results have not been modified.")
    return dict(protocol, pool_snapshot=snapshot, implementation_sha256=implementation,
                synthetic_sha256=resources, resume_fingerprint=fingerprint)


def aggregate(run_dir: Path, pool: pd.DataFrame) -> None:
    results = load_results(run_dir / RESULT_FILE)
    if not results:
        print("No finished jobs to aggregate.")
        return
    from scripts.prepare_oolel_lora import pool_snapshot
    protocol_path = run_dir / "protocol.json"
    if protocol_path.is_file():
        snapshot = json.loads(protocol_path.read_text(encoding="utf-8")).get("pool_snapshot")
        if snapshot is not None and snapshot != pool_snapshot(pool):
            raise ValueError("Pool changed since this run. Restore the original data before aggregating.")
    by_id = pool.set_index("source_id")
    seed_rows, video_rows = [], []
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        groups.setdefault((r["synthetic"], r["fraction"], r["seed"]), []).append(r)
    for (synthetic, fraction, seed), folds in sorted(groups.items()):
        frames = [by_id.loc[f["test_source_ids"]].reset_index() for f in folds]
        for fold, frame in zip(folds, frames):
            m = normalization_metrics(frame["source_text"].tolist(), fold["predictions"], frame["target_text"].tolist())
            video_rows.append(dict(synthetic=synthetic, fraction=fraction, seed=seed, video=fold["video"],
                                   train_rows=fold["train_rows"], test_rows=fold["test_rows"],
                                   **{k: m[k] for k in METRIC_COLUMNS}, fallback_rows=fold["fallback_rows"]))
        flat = pd.concat(frames, ignore_index=True)
        predictions = [p for f in folds for p in f["predictions"]]
        m = normalization_metrics(flat["source_text"].tolist(), predictions, flat["target_text"].tolist())
        ident = normalization_metrics(flat["source_text"].tolist(), flat["source_text"].tolist(), flat["target_text"].tolist())
        seed_rows.append(dict(
            synthetic=synthetic, fraction=fraction, seed=seed, folds=len(folds),
            mean_train_rows=float(np.mean([f["train_rows"] for f in folds])), test_rows=len(flat),
            **{k: m[k] for k in METRIC_COLUMNS}, identity_cer=ident["cer"], identity_wer=ident["wer"],
            fallback_rows=sum(f["fallback_rows"] for f in folds), truncated_rows=sum(f["truncated_rows"] for f in folds),
        ))
    seeds = pd.DataFrame(seed_rows)
    videos = pd.DataFrame(video_rows)
    keys = ["synthetic", "fraction"]
    curve = seeds.groupby(keys).mean(numeric_only=True).reset_index().drop(columns="seed")
    curve["cer_seed_std"] = seeds.groupby(keys)["cer"].std(ddof=0).fillna(0).values
    seeds.to_csv(run_dir / "pooled_by_seed.csv", index=False)
    videos.to_csv(run_dir / "per_video.csv", index=False)
    curve.to_csv(run_dir / "learning_curve.csv", index=False)

    lines = ["# Oolel-Corrector LoRA, leave-one-video-out", "",
             f"Pool: {len(pool)} reviewed pairs from {pool['video_url'].nunique()} videos. Metrics pooled over all "
             "held-out rows (corpus level), mean over seeds. Same folds as the MoNoise runs.", "",
             "| stage 1 | fraction | train rows/fold | CER | WER | chrF | correction F1 | precision | recall | exact | fallbacks | identity CER |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in curve.sort_values(keys).iterrows():
        lines.append(f"| {r.synthetic} | {r.fraction:.2f} | {r.mean_train_rows:.0f} | {r.cer:.4f} (+/-{r.cer_seed_std:.4f}) | "
                     f"{r.wer:.4f} | {r.chrf:.1f} | {r.correction_f1:.3f} | {r.correction_precision:.3f} | "
                     f"{r.correction_recall:.3f} | {r.exact_match:.3f} | {r.fallback_rows:.0f} | {r.identity_cer:.4f} |")
    if all("decode_seconds" in r for r in results):
        timing = pd.DataFrame([{
            "synthetic": r["synthetic"], "fraction": r["fraction"], "load": r["load_seconds"],
            "stage1": r["stage1_seconds"], "gold": r["gold_seconds"], "decode": r["decode_seconds"],
            "total": r["total_seconds"]} for r in results])
        mean = timing.groupby(["synthetic", "fraction"]).mean().reset_index()
        count = timing.groupby(["synthetic", "fraction"]).size().values
        lines += ["", "## Time per job (seconds, mean)", "",
                  "| stage 1 | fraction | jobs | load | stage 1 training | gold training | decoding | total |",
                  "|---|---|---|---|---|---|---|---|"]
        for (_, r), n in zip(mean.iterrows(), count):
            lines.append(f"| {r.synthetic} | {r.fraction:.2f} | {n} | {r.load:.0f} | {r.stage1:.0f} | {r.gold:.0f} | "
                         f"{r.decode:.0f} | {r.total:.0f} |")
        lines.append(f"\nTotal job time: {timing['total'].sum() / 60:.1f} minutes over {len(timing)} jobs.")
    top = videos["fraction"].max()
    lines += ["", f"## Per held-out video (fraction {top:.2f}, mean over seeds)", "",
              "| stage 1 | video | train | test | CER | WER | F1 | fallbacks |", "|---|---|---|---|---|---|---|---|"]
    per = videos[videos["fraction"].eq(top)].groupby(["synthetic", "video"]).mean(numeric_only=True).reset_index()
    for _, r in per.iterrows():
        lines.append(f"| {r.synthetic} | {r.video.rsplit('=', 1)[-1]} | {r.train_rows:.0f} | {r.test_rows:.0f} | "
                     f"{r.cer:.4f} | {r.wer:.4f} | {r.correction_f1:.3f} | {r.fallback_rows:.0f} |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


# ----------------------------------------------------------------------------- inspection
def inspect(tok, pool, args) -> None:
    sample = pool.iloc[0]
    example = make_example(tok, sample["source_text"], sample["target_text"], 10**6)
    split = example["labels"].index(next(t for t in example["labels"] if t != -100))
    print("--- PROMPT (masked from the loss) ---")
    print(tok.decode(example["input_ids"][:split]))
    print("--- ANSWER (trained) ---")
    print(tok.decode(example["input_ids"][split:]))
    lengths = [len(make_example(tok, s, t, 10**6)["input_ids"]) for s, t in zip(pool["source_text"], pool["target_text"])]
    print(f"\n{len(lengths)} pool examples: tokens mean {np.mean(lengths):.0f}, p95 {np.percentile(lengths, 95):.0f}, "
          f"max {max(lengths)}; {sum(n > args.max_seq_len for n in lengths)} longer than --max-seq-len {args.max_seq_len}")
    print(f"stop ids: {end_ids(tok)}; pad id: {tok.pad_token_id}")


# ----------------------------------------------------------------------------- main
def main() -> None:
    # Windows terminals/piped logs may otherwise use cp1252, which cannot print
    # all Wolof characters or the tokenizer's multilingual chat template.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args()
    run_dir = args.output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pool = load_pool()
    videos = sorted(pool["video_url"].unique())
    if args.only_videos:
        wanted = {v.rsplit("=", 1)[-1] for v in args.only_videos}
        selected = [v for v in videos if v.rsplit("=", 1)[-1] in wanted]
    else:
        selected = videos[: args.max_folds] if args.max_folds else videos
    print(f"Pool: {len(pool)} pairs, {len(videos)} videos; running folds: "
          + ", ".join(f"{v.rsplit('=', 1)[-1]}={int(pool['video_url'].eq(v).sum())}" for v in selected), flush=True)
    if args.aggregate_only:
        aggregate(run_dir, pool)
        return

    tok, model_path = load_tokenizer(args, weights=not args.inspect)
    if args.inspect:
        inspect(tok, pool, args)
        return

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA device found; this will be extremely slow.", flush=True)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name()} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)", flush=True)
    protocol = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    protocol.update(pool_rows=len(pool), videos=videos, model_path=str(model_path),
                    started_utc=datetime.now(timezone.utc).isoformat(), torch=torch.__version__)
    protocol = ensure_resume_protocol(run_dir, protocol, pool)
    (run_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    done = {job_key(r) for r in load_results(run_dir / RESULT_FILE)}
    jobs = [dict(synthetic=y, fraction=f, seed=s, fold=videos.index(v), video=v)
            for y in args.synthetic for f in args.fractions for s in args.seeds for v in selected
            if (y, f, s, videos.index(v)) not in done]
    print(f"{len(jobs)} jobs to run ({len(done)} already finished)", flush=True)
    started, finished = time.time(), 0
    # Job cost in "row equivalents": training rows (when training) plus a fixed share for loading and decoding.
    cost = [(len(select_training_rows(pool, j)) if args.epochs > 0 else 0) + 100 for j in jobs]
    done_cost = 0
    for job_number, job in enumerate(jobs):
        print(f"\n[{job_number + 1}/{len(jobs)}] stage1={job['synthetic']} fraction={job['fraction']} seed={job['seed']} "
              f"held-out video={job['video'].rsplit('=', 1)[-1]}", flush=True)
        try:
            result = run_job(job, pool, tok, model_path, args, device, run_dir)
        except Exception:  # keep going; a failed job is retried on rerun
            traceback.print_exc()
            continue
        with open(run_dir / RESULT_FILE, "a", encoding="utf-8") as sink:
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
        finished += 1
        done_cost += cost[job_number]
        elapsed = time.time() - started
        remaining = sum(cost) - done_cost
        print(f"  done in {result['total_seconds']}s (load {result['load_seconds']}s, stage 1 {result['stage1_seconds']}s, "
              f"gold {result['gold_seconds']}s, decode {result['decode_seconds']}s); fallbacks {result['fallback_rows']}"
              f"/{result['test_rows']}; elapsed {elapsed / 60:.1f}m, ETA {elapsed / done_cost * remaining / 60:.1f}m "
              "(weighted by training rows)", flush=True)
    aggregate(run_dir, pool)
    print(f"\nDone. Results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
