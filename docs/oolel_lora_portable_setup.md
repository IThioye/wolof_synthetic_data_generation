# Run Oolel LoRA on another computer

This is the setup companion to [the evaluation guide](oolel_lora_finetuning.md).
It prepares inputs only; no training is started automatically.

## What travels with the branch

`experiment/oolel-batch-annotation-v2` contains the human references, campaign
review history, frozen Gold splits, training/evaluation scripts and metrics.
You do **not** need the full YouTube corpus, F5 adapter, an old virtual environment,
lookup dictionaries, or personal absolute paths. This experiment starts from the
base Oolel-Corrector, not F5.

The committed pool currently contains **450 pairs from five videos**: 142 original
Gold-train + 234 kept assisted reviews + 74 kept paired reviews. The earlier
479-pair results quoted in the evaluation guide need their original data snapshot
before they can be used as a matched comparison. Both machines should print the
same pool hash, not merely report the same branch name.

## 1. Recover the branch and create a training environment

Stop Flask before pulling. Use one reviewer checkout at a time. In a clean
checkout of the annotation branch, from the repository root:

```powershell
git pull --ff-only
py -3.11 -m venv .venv-oolel-lora
.\.venv-oolel-lora\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a **CUDA build of PyTorch first**, using the command for the other
machine from [PyTorch's installation selector](https://pytorch.org/get-started/locally/).
Then install the focused stack (no OCR, scraping or UI dependencies):

```powershell
python -m pip install -r requirements-oolel-lora.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python scripts/prepare_oolel_lora.py --check
```

If activation is blocked, use `.\.venv-oolel-lora\Scripts\python.exe` in place
of `python`. Do not mix the global Python installation and the virtual environment.

`--check` is offline. It reports package versions, CUDA availability, per-video
counts and the pool's content/order hash. It also checks for input overlap with
frozen dev/test. Those splits are used only for overlap checks, never fitting.

## 2. Download the pinned base corrector

```powershell
python scripts/prepare_oolel_lora.py --download-model
python scripts/finetune_oolel_lora_cv.py --inspect --local-files-only
```

About 3.1 GB of model weights plus tokenizer/config files are downloaded into
the normal Hugging Face cache. The revision is pinned by the annotation branch,
and the weights are checked against the project's existing SHA-256 reference.
Rerun the same command after an interrupted download; the Hub cache is reused.
If authentication is requested, sign in locally. Never commit an access token.

`--inspect` loads only the tokenizer, prints the masked prompt and supervised
answer, and checks example lengths. It does not train.

## 3. Optional: restore M4 synthetic pairs

Skip this section for Gold-only adaptation.

```powershell
python scripts/prepare_oolel_lora.py --prepare-m4
```

This reuses the existing external-data downloader for the pinned public Oolel
dataset. It checks the raw content hash, reconstructs the historical **3,433-pair
CSV**, and checks that CSV's SHA-256 before writing
`data/synthetic/m4_oolel_external_pairs.csv`. Historical manifests stay unchanged.
An existing different CSV is not overwritten. Model weights and restored datasets
remain local and ignored by Git.

`--local-files-only` forbids downloads: the model must already be cached; for M4,
the verified raw parquet or prepared CSV must already exist. M1 and other synthetic
methods are not provisioned by this helper.

## 4. Run checks, then launch training yourself

Start with a small smoke run, even on a larger GPU:

```powershell
python scripts/finetune_oolel_lora_cv.py --run-name smoke_portable --max-folds 1 --fractions 0.25 --batch-size 1 --eval-batch-size 1 --grad-checkpointing --local-files-only
```

Then run the comparison, using new run names:

```powershell
# Base corrector: inference only, no adapter training.
python scripts/finetune_oolel_lora_cv.py --run-name base_portable --epochs 0 --eval-batch-size 1 --local-files-only

# Gold-only LoRA: full training fraction, all five held-out videos.
python scripts/finetune_oolel_lora_cv.py --run-name gold_portable --fractions 1.0 --batch-size 1 --eval-batch-size 1 --grad-checkpointing --local-files-only

# Optional M4 stage, then Gold adaptation, using the same folds.
python scripts/finetune_oolel_lora_cv.py --run-name m4_gold_portable --synthetic m4 --fractions 1.0 --batch-size 1 --eval-batch-size 1 --grad-checkpointing --local-files-only
```

These are native BF16 LoRA runs, **not 4-bit QLoRA**. Batch sizes of 1 are a
conservative starting point for the original 8 GB GPU. Measure memory on the
other machine before increasing them. Training batch size affects optimization;
keep it fixed across the comparisons and record it, rather than changing it
halfway through a run. Add `--fractions 0.25 0.5 0.75 1.0` only when ready for a
larger learning-curve experiment.

## Resume and synchronization

Rerun the same training command to skip completed jobs. An interrupted fold is
restarted from its beginning; optimizer/step state is not checkpointed. Changes
to the human pool (including order), synthetic files, training settings or
implementation require a **new run name**. The script refuses incompatible
reuse rather than silently combining results. Older jobs without fingerprints
also require a new name. Aggregation requires the original human pool.

The setup helper writes a local receipt to
`artifacts/oolel_lora_setup/receipt.json`. Training outputs go to
`results/oolel_lora_cv/<run-name>/`; the protocol records input fingerprints and
settings. Commit the small summaries, CSVs, protocol and, if useful, raw-output
JSONL. Do not commit the environment, model cache or adapter weights. Stop Flask
and pull before resuming reviews on another machine.

No experiment outcomes are promised by this setup. Compare with a MoNoise run
using the **same frozen pool**, and treat repeated tuning on these five videos
as exploratory rather than a new independent test.
