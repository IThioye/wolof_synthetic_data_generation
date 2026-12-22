"""Portable preflight and pinned downloads for the Oolel LoRA CV experiment.

No training, review updates, or historical manifest rewrites are performed.
Without flags this checks the checked-out human pool, entirely offline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_SHA256 = "82811d8abe2828e7cc4020f4a73eac4ee0efd60c7b75df3190576359fc1ee0a4"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pool_snapshot(pool):
    """Fingerprint content AND order: fold sampling depends on the row order."""
    columns = ["source_id", "source_text", "target_text", "video_url"]
    payload = pool[columns].fillna("").astype(str).to_csv(index=False, lineterminator="\n")
    return {"sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "rows": len(pool), "videos": pool.video_url.value_counts().sort_index().to_dict()}


def verify_model(path):
    weights = Path(path) / "model.safetensors"
    if sha256(weights) != MODEL_SHA256:
        raise ValueError(f"Pinned Oolel model weight checksum mismatch: {weights}")
    return {"path": str(path), "weights_sha256": MODEL_SHA256}


def download_model(*, local_files_only=False):
    from huggingface_hub import snapshot_download
    from src.annotation.oolel_assistance import OOLEL_MODEL_ID, OOLEL_REVISION

    print(f"Preparing {OOLEL_MODEL_ID}@{OOLEL_REVISION} (~3.1 GB weights).", flush=True)
    path = snapshot_download(
        OOLEL_MODEL_ID, revision=OOLEL_REVISION, local_files_only=local_files_only,
        allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.safetensors"],
    )
    result = verify_model(path)
    print("Model verified. The training script can now use --local-files-only.", flush=True)
    return result


def write_verified_m4(raw, destination, manifest):
    """Recreate exactly the historical CSV; refuse unexpected output before writing."""
    from src.generation.oolel_baseline import prepare_oolel

    accepted, _ = prepare_oolel(raw, revision=manifest["revision"])
    # Historical exports used the platform default (CRLF on Windows). Resolve
    # against the frozen hash, never against the machine running this script.
    for ending in ("\n", "\r\n"):
        content = accepted.to_csv(index=False, lineterminator=ending).encode("utf-8")
        actual = hashlib.sha256(content).hexdigest()
        if actual == manifest["output_sha256"]:
            break
    else:
        raise ValueError(f"Regenerated M4 checksum mismatch: {actual}")
    destination = Path(destination)
    if destination.exists():
        if sha256(destination) != actual:
            raise ValueError(f"Refusing to overwrite different M4 data: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".csv.tmp")
        temporary.write_bytes(content)
        temporary.replace(destination)
    return {"path": str(destination), "rows": len(accepted), "sha256": actual}


def prepare_m4(*, local_files_only=False):
    import pandas as pd
    from scripts.download_external_data import download, load_registry, verify
    from src.config import M4_OOLEL_MANIFEST_PATH, M4_OOLEL_PATH

    manifest = json.loads(M4_OOLEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    if M4_OOLEL_PATH.exists():
        if sha256(M4_OOLEL_PATH) != manifest["output_sha256"]:
            raise ValueError(f"Existing M4 differs from the frozen export: {M4_OOLEL_PATH}")
        return {"path": str(M4_OOLEL_PATH), "rows": manifest["accepted_rows"],
                "sha256": manifest["output_sha256"]}
    specification = load_registry()["oolel"]
    if specification["revision"] != manifest["revision"]:
        raise ValueError("M4 registry and historical manifest revisions differ")
    if local_files_only:
        verify("oolel", specification)
    else:
        download("oolel", specification, force=False)
    raw = pd.read_parquet(ROOT / specification["target_path"])
    result = write_verified_m4(raw, M4_OOLEL_PATH, manifest)
    print(f"M4 verified: {result['rows']} pairs. Historical manifest unchanged.", flush=True)
    return result


def environment():
    packages = {}
    for package in ("torch", "transformers", "peft", "accelerate", "huggingface_hub",
                    "pandas", "numpy", "rapidfuzz", "datasets", "pyarrow", "safetensors"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    hardware = {}
    try:
        import torch
        hardware = {"cuda": torch.cuda.is_available(), "cuda_build": torch.version.cuda}
        if hardware["cuda"]:
            hardware.update(gpu=torch.cuda.get_device_name(0),
                            vram_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
                            bf16=torch.cuda.is_bf16_supported())
    except ImportError:
        pass
    return {"python": platform.python_version(), "packages": packages, "hardware": hardware}


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="offline human-data and environment check")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--prepare-m4", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    from src.modeling.campaign_pool import load_pool
    from src.annotation.oolel_assistance import OOLEL_MODEL_ID, OOLEL_REVISION

    pool = load_pool()
    report = {"pool": pool_snapshot(pool), "model_id": OOLEL_MODEL_ID,
              "model_revision": OOLEL_REVISION, **environment()}
    try:
        report["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        report["git_commit"] = None
    if args.download_model:
        report["model"] = download_model(local_files_only=args.local_files_only)
    if args.prepare_m4:
        report["m4"] = prepare_m4(local_files_only=args.local_files_only)
    output = ROOT / "artifacts/oolel_lora_setup/receipt.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Setup receipt: {output}")
    if not report["hardware"].get("cuda"):
        print("WARNING: CUDA unavailable. Do not start a full training run in this environment.")


if __name__ == "__main__":
    main()
