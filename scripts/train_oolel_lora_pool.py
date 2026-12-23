"""Train ONE Oolel-Corrector LoRA adapter on the whole human-reviewed pool, for annotation assistance.

Same recipe as the leave-one-video-out evaluation in ``finetune_oolel_lora_cv.py`` (gold rows only,
no synthetic stage, 3 epochs, LR 2e-4, r=16), but every pooled pair is used for training. The frozen
Gold dev/test rows are never trained on (``load_pool`` refuses overlap). There is nothing to score
here: the quality estimate is the leave-one-video-out result (CER about 0.085 on unseen videos).

    python scripts/train_oolel_lora_pool.py --name pool_v1 --local-files-only

The adapter and a manifest (pool hash, recipe, base revision, adapter checksum) are written to
``checkpoints/annotation_lora/<name>/``. Use it with
``scripts/prepare_oolel_assisted_annotation.py --campaign oolel_lora_pool_v1 --lora-adapter <dir>``.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import finetune_oolel_lora_cv as cv  # noqa: E402
from prepare_oolel_lora import pool_snapshot, sha256  # noqa: E402
from src.annotation.oolel_assistance import OOLEL_REVISION  # noqa: E402
from src.config import CHECKPOINTS_DIR  # noqa: E402
from src.modeling.campaign_pool import load_pool  # noqa: E402

MANIFEST = "train_manifest.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", required=True, help="adapter name, e.g. pool_v1 (use a new name when the pool changes)")
    p.add_argument("--output-root", type=Path, default=CHECKPOINTS_DIR / "annotation_lora")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--model-revision", default=OOLEL_REVISION)
    p.add_argument("--local-files-only", action="store_true")
    return p.parse_args()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args()
    out = args.output_root / args.name
    if out.exists():
        raise SystemExit(f"{out} already exists. Use a new --name (the pool changes between rounds).")

    pool = load_pool()
    snapshot = pool_snapshot(pool)
    print(f"Training on the whole pool: {len(pool)} pairs from {len(snapshot['videos'])} videos "
          f"(pool hash {snapshot['sha256'][:12]}...)", flush=True)

    import torch
    from peft import LoraConfig, get_peft_model

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (the same machine as the LoRA evaluation runs).")
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok, model_path = cv.load_tokenizer(args)
    model = cv.load_base(model_path, "cuda")
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    if args.grad_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    examples, skipped = cv.build_examples(tok, pool, args.max_seq_len)
    print(f"{len(examples)} training examples ({skipped} skipped as too long)", flush=True)

    began = time.time()
    losses = cv.train_stage(model, tok, examples, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                            seed=args.seed, device="cuda", label="pool")
    seconds = time.time() - began

    temporary = out.with_name(out.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    adapter_dir = temporary / "adapter"
    model.save_pretrained(str(adapter_dir))
    manifest = {
        "name": args.name,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": "soynade-research/Oolel-Corrector",
        "base_revision": args.model_revision,
        "pool": snapshot,
        "recipe": {k: v for k, v in vars(args).items() if k not in ("output_root", "name", "local_files_only")},
        "training_examples": len(examples),
        "skipped_long_examples": skipped,
        "epoch_loss": losses,
        "train_seconds": round(seconds, 1),
        "adapter_sha256": {name: sha256(adapter_dir / name)
                           for name in ("adapter_config.json", "adapter_model.safetensors")},
        "torch": torch.__version__,
    }
    (temporary / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out)
    print(f"\nDone in {seconds / 60:.1f} min. Epoch losses {losses}. Adapter: {out / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
