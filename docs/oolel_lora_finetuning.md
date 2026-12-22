# Oolel-Corrector LoRA fine-tuning (leave-one-video-out)

For a fresh machine, start with [the portable setup](oolel_lora_portable_setup.md):
focused dependencies, pinned downloads, offline preflight and safe run commands.

This guide runs `scripts/finetune_oolel_lora_cv.py`, which fine-tunes
`soynade-research/Oolel-Corrector` with a LoRA adapter on the human-reviewed
campaign data and scores it on videos it never saw. It exists to answer one
question: **does a sentence-level model beat the MoNoise ranker on the same data?**

## What it does

- **Data:** the locked Gold-train rows plus every `keep` row of
  `data/annotations/campaigns/*/gold_annotations.csv` (479 pairs from 5 videos at the
  time of writing, content hash `9270d9ca...83a1`; the pool grows as you annotate, and any
  change needs a new run name). Loaded by
  `src/modeling/campaign_pool.py`, the same loader the MoNoise evaluation uses. The
  frozen Gold-dev/test rows are read only for overlap checks, not training or
  selection, and the script stops if a pool input matches one.
- **Folds:** one video is held out at a time (5 videos = 5 folds, in the same order and with
  the same training-row sampling as `scripts/run_monoise_campaign_cv.py`).
- **Training:** a fresh LoRA adapter (rank 16, all linear layers) on the Oolel-Corrector base
  model, trained on the other videos' pairs with the model's own ChatML prompt and
  `<CORRECTION>...</CORRECTION>` answer format. Loss is computed on the answer only.
  Optionally a first stage on synthetic pairs (`--synthetic m4`) before the gold stage.
- **Scoring:** greedy decoding of the held-out video, then the same metrics as MoNoise
  (CER, WER, chrF, correction precision/recall/F1). If a generation is empty or hits the token limit,
  the unchanged source is used and counted as a *fallback*.
- **No tuning on the held-out video.** Epochs and learning rate are fixed up front. If you
  change them after looking at fold results, the cross-validation becomes optimistic and you
  will need fresh data to confirm the result.
- It starts from the **base Oolel-Corrector**, not the old F5 adapter. The F5 training code and
  adapter are not in this repository, so F5 numbers are not comparable.

## Requirements (other computer, F5 environment)

- An NVIDIA GPU with bf16 support. The model is about 3 GB in bf16, so the default settings should
  fit on a 16 GB GPU (memory use was not measured; see the troubleshooting table if it runs out).
  CPU-only will not work in practice.
- Python packages: `torch` (CUDA build), `transformers`, `peft`, `huggingface_hub`, `pandas`,
  `numpy`, `rapidfuzz`. The F5 environment already has these. `peft` must support
  `target_modules="all-linear"` (0.8 or newer).
- The pinned base model (revision `7843cb00b5cc0581058384320ec74acee5a4d9dc`, about 3.1 GB). If
  the F5 environment already cached it, add `--local-files-only` so nothing is downloaded.
- For the synthetic stage only: `data/synthetic/m4_oolel_external_pairs.csv` (gitignored). Create it with

  ```powershell
  python scripts/prepare_oolel_lora.py --prepare-m4
  ```

  This reproduces the frozen M4 CSV byte for byte without rewriting tracked manifests.

## Steps

From the repository root, after `git pull` on branch `experiment/oolel-batch-annotation-v2`:

**1. Check the data and prompt format (no GPU needed, a few seconds).**

```powershell
python scripts/finetune_oolel_lora_cv.py --inspect --local-files-only
```

It prints one training example with the prompt (not trained on) and the answer (trained on),
and the token-length statistics. Check that the answer part looks like
`<CORRECTION>...</CORRECTION><|im_end|>` and that few or no rows exceed `--max-seq-len`.

**2. Smoke test and timing (one fold, small).**

```powershell
python scripts/finetune_oolel_lora_cv.py --run-name smoke --max-folds 1 --fractions 0.25 --local-files-only
```

Note the training seconds and decoding seconds it prints. A full run is roughly
`jobs x (load + train + decode)`, where `jobs = stage-1 options x fractions x seeds x 5 folds`.
Delete `results/oolel_lora_cv/smoke` afterwards.

**3. Zero-shot baseline (no training, only decoding).**

```powershell
python scripts/finetune_oolel_lora_cv.py --run-name zero_shot --epochs 0 --local-files-only
```

This is the unmodified Oolel-Corrector on every video. Fine-tuning is only worth it if it
beats this.

**4. Gold-only LoRA, learning curve.**

```powershell
python scripts/finetune_oolel_lora_cv.py --run-name lora_gold --fractions 0.25 0.5 0.75 1.0 --local-files-only
```

**5. With an M4 first stage.**

```powershell
python scripts/finetune_oolel_lora_cv.py --run-name lora_m4 --synthetic m4 --fractions 0.25 0.5 0.75 1.0 --local-files-only
```

Add `--seeds 2026 2027` to any run to average two seeds (doubles the time). Runs are
resumable: rerun the same command and finished jobs are skipped. Data, recipe and
implementation fingerprints must match; otherwise use a new run name. Interrupted
folds restart from the beginning, not an optimizer checkpoint. Every job prints its
training loss every 10 steps, decoding progress, and an ETA. If a job fails (for example
out of memory), the others continue and it is retried on rerun.

## Reading the results

Each run writes `results/oolel_lora_cv/<run-name>/`:

| File | Content |
|---|---|
| `summary.md` | pooled CER, WER, chrF, correction F1, precision, recall, fallbacks, and the identity baseline per fraction; per-video table; time per job (load, stage 1, gold training, decoding) |
| `learning_curve.csv`, `pooled_by_seed.csv`, `per_video.csv` | the same numbers as tables |
| `job_results.jsonl` | one line per fold with predictions, raw model outputs and training losses |
| `protocol.json` | every argument and package version used |

MoNoise reference numbers (all training rows, seed 2026) are below. They were computed on the
same 479 pairs as the committed pool (the MoNoise protocol recorded only the row count, not the
content hash). If the pool grows, rerun MoNoise on the new pool before comparing:

| Method | CER | WER | correction F1 |
|---|---|---|---|
| identity (no change) | 0.2252 | 0.592 | - |
| MoNoise, gold only | 0.1475 | 0.386 | 0.275 |
| MoNoise, M1+M4 stage 1 | 0.1300 | 0.361 | 0.295 |

Things to check besides the headline CER:

- **Fallbacks:** a high count means the model often produced nothing usable.
- **Fraction 0.25 vs 1.0:** a big gap means the model is still data-hungry; the smaller the gap,
  the more extra annotation is worth less than better data variety.
- **Per video:** a model that wins on average but loses badly on one video is fragile.
- **Zero-shot vs fine-tuned:** the gain from adaptation. Zero-shot should be near the quality of the
  pre-annotations you reviewed.
- Assess uncertainty with paired comparisons, multiple seeds and per-video scores;
  there is no universal CER difference below which a result is necessarily noise.

## If something goes wrong

| Problem | Try |
|---|---|
| CUDA out of memory while training | `--batch-size 4`, `--grad-checkpointing`, or `--max-seq-len 256` |
| Out of memory while decoding | `--eval-batch-size 4` |
| `pad_token`, `<|im_end|>` or chat template errors | run `--inspect` and send me the output; the script expects ChatML |
| It tries to download the model | the pinned snapshot is not cached; drop `--local-files-only` once |
| M4 file not found | create it as described in the requirements |
| Lots of fallbacks | look at `raw_outputs` in `job_results.jsonl` for the failing rows |

## Bringing results back

Commit only the small files, for example:

```powershell
git add results/oolel_lora_cv/lora_gold/summary.md results/oolel_lora_cv/lora_gold/*.csv results/oolel_lora_cv/lora_gold/protocol.json
git commit -m "Add Oolel LoRA CV results (gold only)"
git push
```

`job_results.jsonl` holds the raw outputs (useful for error analysis) and can be committed too
if its size is reasonable. Do not commit adapters (`--save-adapters`) or the model.

## Licences

Oolel-Corrector is AGPL-3.0 and the M4 data (Oolel Non-Standard-Orthography) is CC BY-SA 4.0.
Adapters trained from them carry those obligations if distributed.
