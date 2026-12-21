"""Pinned local F5 inference for offline annotation; no model is loaded by Flask."""
from pathlib import Path

from .oolel_assistance import BASELINE_PROMPT_V1, OOLEL_MODEL_ID, OOLEL_REVISION

STUDY = "ec0f0d2bdbfcdb76"
STEP = 192
ADAPTER = "787f7a9a3f76cc6d9b06e535daa21e9e8cd49f05e944954ee445d08ddc632531"
MODEL = OOLEL_MODEL_ID + "+F5-step192"


class F5Corrector:
    model_id = MODEL
    revision = ADAPTER
    system_prompt = BASELINE_PROMPT_V1
    max_new_tokens = 512

    def __init__(self):
        from peft import PeftModel
        from src.config import CHECKPOINTS_DIR
        from src.generation.benchmark_baselines import sha256_file
        from src.oolel_normalization import models
        from src.oolel_normalization.config import ROOT, digest, read

        folder = Path("gold_adaptation_v1") / STUDY
        meta = read(ROOT / folder / "F5/selected.json")
        protocol = read(ROOT / folder / "protocol.json")
        path = CHECKPOINTS_DIR / folder / "F5" / f"checkpoint-{STEP}"
        actual = digest([sha256_file(path / name) for name in
                         ("adapter_config.json", "adapter_model.safetensors")])
        self.spec = protocol["prompt"]
        if (meta["arm"] != "F5" or meta["step"] != STEP or actual != meta["adapter_digest"]
                or actual != ADAPTER or digest(protocol) != meta["protocol"]
                or self.spec["system"] != self.system_prompt
                or self.spec["model_info"]["revision"] != OOLEL_REVISION):
            raise ValueError("Incompatible F5 adapter or prompt; refusing to generate")
        self.runtime = models.runtime(device="cuda", precision="bf16", budget=self.max_new_tokens)
        if self.runtime != protocol["environment"]["runtime"]:
            raise ValueError("F5 inference configuration differs from the selected run")
        models.fingerprint("corrector")
        base, self.tokenizer, _ = models.load("corrector", self.runtime)
        self.model = PeftModel.from_pretrained(base, str(path), is_trainable=False,
                                              local_files_only=True).eval()

    def correct(self, text):
        from src.oolel_normalization.inference import infer

        row = infer(self.model, self.tokenizer, self.spec, [text], self.runtime)[0]
        if row["flags"] or row["status"] != "generated":
            raise ValueError(f"Unusable F5 output: {row['status']} {row['flags']}")
        return row["prediction"]
