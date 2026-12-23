# Expanded annotation source pool

`data/filtered_data.csv` is now the default **annotation candidate pool**, not
just the output of the old LLM language filter. It is included on the annotation
branch, so another machine does not need the 45 MB cleaned corpus to generate
new batches.

## Contents and provenance

- First **5,498 rows**: the previous filtered file, in its original order, with
  original IDs, text, video URL and classification flag preserved.
- Then **220,014 rows**: remaining cleaned comments, retaining original clean-corpus
  row IDs. Empty and normalized-text duplicate additions were removed.
- Total: **225,512 rows from 193 videos**, approximately **28.7 MB** as CSV.
- The old file is preserved as `data/annotation_sources/filtered_classified_v1.csv`.
- `data/filtered_data_manifest.json` records counts, ordering, hash and caveats.

`source_index` is the permanent identity, **not the line number in this expanded
CSV**. Never reset it, including when sorting the CSV. Existing reviews, discarded
comments and queued candidates are excluded by source ID and normalized source
text when a new batch is chosen. Discarding a comment does not make it eligible
again under another ID.

The legacy prefix contains 140 repeated normalized texts. They were deliberately
retained so no old rows were lost; selection suppresses them. Three legacy texts
differ slightly from the original clean-corpus spelling (IDs recorded in the
manifest). The legacy versions were retained rather than rewriting annotation inputs.

The appended comments have passed the original cleaning/rough French-ratio
filter, **not** the additional Wolof/informal LLM screen. Their
`is_informally_code_switched` value is blank (unknown), not True. Expect to discard
French-only, irrelevant, ambiguous or otherwise unsuitable comments during review.
`annotation_pool_origin` distinguishes `legacy_filtered` from `clean_corpus`.

The file prefix is preserved for provenance, **not a requirement to exhaust those
five videos first**. Batch selection stays video-balanced. Frozen Gold-dev/test
videos remain excluded from LoRA/paired campaigns.

## Generate a new batch on the other computer

Pull the annotation branch with Flask stopped. Follow
[the portable model setup](oolel_lora_portable_setup.md) to install a CUDA PyTorch
build and `requirements-oolel-lora.txt`; install
`requirements-oolel-annotation.txt` for the review UI. The base-model download
helper is `python scripts/prepare_oolel_lora.py --download-model`.

Do not point `PFE_DATA_DIR` at an old five-video dataset. The default paths now
use the checked-out pool, even when old cleaned/classifier files exist locally.

Using the pool-trained LoRA adapter already on that computer:

```powershell
python scripts/prepare_oolel_assisted_annotation.py --campaign oolel_lora_pool_v1 --pool-report
python scripts/prepare_oolel_assisted_annotation.py --campaign oolel_lora_pool_v1 --add 100 --generate --lora-adapter checkpoints/annotation_lora/pool_v1 --local-files-only
python scripts/run_oolel_batch_annotation.py --campaign oolel_lora_pool_v1
```

Replace the campaign and adapter path with the ones actually used on that machine.
If the adapter does not exist, train it yourself with
`python scripts/train_oolel_lora_pool.py --name pool_v1 --local-files-only` first.
Use a new campaign when using a different adapter. This is the newer single-LoRA
workflow; it does not require the old F5 or MoNoise experimental artifacts.

Generate incrementally: rerunning `--generate` alone resumes missing suggestions;
rerunning `--add 100` selects another 100 rows. Do not review on two machines at
once. Before switching machines, stop Flask, commit and push that campaign's
candidates, manifests, suggestion caches, reviews, corrections and correction
memory; pull before continuing elsewhere. LoRA campaign files are allowlisted
in `.gitignore`; event logs, model weights and adapters remain local.

If starting from a fresh machine, a ready-made adapter is not downloaded from
GitHub: it must be transferred separately from its trusted training machine
(with its `train_manifest.json`) or retrained. The pinned **base** model has a
download protocol; the project-specific adapter is not publicly hosted.

## Rebuild on the original research computer

```powershell
python scripts/build_annotation_source_pool.py --clean "PATH/TO/data/youtube/clean_data.csv"
```

This uses the preserved legacy snapshot and reconstructs the expanded file.
It does not alter annotations, prepared batches, frozen splits or the clean
corpus. It must not be used to replace the classification input or to renumber
that corpus. The old `get_filtered_dataset.py` still creates the **historical
classifier-positive subset**; its CLI now refuses to overwrite an expanded pool
when this manifest exists. Do not run it as an annotation refresh.

Treat the large pool as a mostly immutable input snapshot. Review progress goes
into small campaign files, not repeated rewrites of this CSV.
