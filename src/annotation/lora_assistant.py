"""Offline pre-annotation with an Oolel-Corrector LoRA trained on the reviewed pool.

The adapter comes from ``scripts/train_oolel_lora_pool.py``. Its manifest pins the base revision and
the adapter checksums, and the checksum becomes the cache revision, so suggestions can never be
mixed between two different adapters. No model is loaded by Flask.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .oolel_assistance import BASELINE_PROMPT_V1, OOLEL_MODEL_ID, OOLEL_REVISION, parse_oolel_output

MANIFEST = "train_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LoraCorrector:
    system_prompt = BASELINE_PROMPT_V1
    max_new_tokens = 256

    def __init__(self, adapter_root: str | Path, local_files_only: bool = False):
        import torch
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        root = Path(adapter_root)
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        adapter = root / "adapter"
        for name, expected in manifest["adapter_sha256"].items():
            if _sha256(adapter / name) != expected:
                raise ValueError(f"Adapter checksum mismatch for {name}; refusing to generate")
        if manifest["base_model"] != OOLEL_MODEL_ID or manifest["base_revision"] != OOLEL_REVISION:
            raise ValueError("Adapter was trained on a different base model revision")
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required to generate a campaign with this model")

        self.model_id = f"{OOLEL_MODEL_ID}+LoRA-pool:{manifest['name']}"
        self.revision = manifest["adapter_sha256"]["adapter_model.safetensors"]
        self.pool_sha256 = manifest["pool"]["sha256"]
        path = snapshot_download(
            OOLEL_MODEL_ID, revision=OOLEL_REVISION, local_files_only=local_files_only,
            allow_patterns=("*.json", "*.jinja", "*.txt", "*.model", "*.safetensors"),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.stop_ids = sorted({im_end, self.tokenizer.eos_token_id} - {None})
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=dtype).to("cuda")
        self.model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False,
                                               local_files_only=True).eval()
        self.model.config.use_cache = True

    def correct(self, text: str) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": str(text)}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens,
                eos_token_id=self.stop_ids, pad_token_id=self.tokenizer.pad_token_id,
            )
        sequence = generated[0, inputs["input_ids"].shape[1]:].tolist()
        end = next((k for k, token in enumerate(sequence) if token in self.stop_ids), None)
        if end is None:
            raise ValueError("Truncated generation (no end token); not offered as a suggestion")
        correction = parse_oolel_output(self.tokenizer.decode(sequence[:end], skip_special_tokens=True))
        if not correction:
            raise ValueError("Empty correction")
        return correction
