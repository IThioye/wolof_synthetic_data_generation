"""The download command alone contacts the Hub. All model loading is local."""
import gc
import platform
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import psutil

from src.generation.benchmark_baselines import sha256_file
from .config import MODELS, WEIGHTS, read, save

FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
         "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json",
         "vocab.json", "merges.txt")


def versions():
    result = {"python": platform.python_version()}
    for name in ("torch", "transformers", "accelerate", "tokenizers", "huggingface_hub",
                 "bitsandbytes", "numpy", "pandas", "jinja2", "rapidfuzz", "safetensors"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def hardware():
    import torch
    cuda = torch.cuda.is_available()
    free, total = torch.cuda.mem_get_info() if cuda else (0, 0)
    return dict(cpu=platform.processor() or platform.machine(), os=platform.platform(),
                ram=psutil.virtual_memory().total, ram_free=psutil.virtual_memory().available,
                cuda=cuda, cuda_build=torch.version.cuda, gpu=torch.cuda.get_device_name() if cuda else None,
                vram=total, vram_free=free, bf16=cuda and torch.cuda.is_bf16_supported())


def runtime(device="auto", precision="auto", bits=0, batch=1, budget=512):
    h = hardware()
    if device == "auto":
        device = "cuda" if h["cuda"] else "cpu"
    allowed = ["fp32"]
    if device == "cuda" and h["cuda"]:
        allowed += ["fp16"] + (["bf16"] if h["bf16"] else [])
    elif device != "cpu":
        raise ValueError("CUDA unavailable")
    if precision == "auto":
        precision = allowed[-1]
    if (precision not in allowed or bits not in (0, 4, 8) or batch < 1 or not 1 <= budget < 32768
            or (bits and (device != "cuda" or not versions()["bitsandbytes"]))):
        raise ValueError(f"Check precision {allowed}, batch, budget, CUDA and bitsandbytes")
    return dict(device=device, precision=precision, bits=bits, batch=batch,
                generation=dict(do_sample=False, num_beams=1, max_new_tokens=budget, use_cache=True,
                                repetition_penalty=1.1, eos_token_id=[151645, 151643], pad_token_id=151643,
                                temperature=1., top_k=50, top_p=1.))


def location(key):
    from huggingface_hub import try_to_load_from_cache
    info = MODELS[key]
    cached = try_to_load_from_cache(info["repo"], "config.json", revision=info["revision"])
    if isinstance(cached, str):
        return Path(cached).parent
    raise FileNotFoundError(f"Run python -m src.oolel_normalization download {key}")


def receipt(key):
    return WEIGHTS / key / MODELS[key]["revision"] / "verified.json"


def files(key):
    return FILES + (("chat_template.jinja",) if key == "corrector" else ())


def verify(key):
    path = location(key)
    if not all((path / name).is_file() for name in files(key)):
        raise FileNotFoundError(f"Run python -m src.oolel_normalization download {key}")
    hashes = {name: sha256_file(path / name) for name in files(key)}
    if hashes["model.safetensors"] != MODELS[key]["sha"]:
        raise ValueError(f"{key}: weight checksum mismatch")
    return hashes


def download(key):
    from huggingface_hub import snapshot_download
    info = MODELS[key]
    print(f"{info['repo']} @ {info['revision']}: {info['size']/1e9:.2f} GB + ~16 MB tokenizer", flush=True)
    try:
        hashes = verify(key)
        print("Reusing verified Hugging Face cache.")
    except FileNotFoundError:
        snapshot_download(info["repo"], revision=info["revision"],
                          allow_patterns=list(files(key)), max_workers=2)
        hashes = verify(key)
    save(receipt(key), hashes)


def fingerprint(key):
    if not receipt(key).exists():
        raise FileNotFoundError(f"Run python -m src.oolel_normalization download {key}")
    hashes = verify(key)
    if hashes != read(receipt(key)):
        raise ValueError("Downloaded files changed; verify using download command")
    return hashes


def tokenizer(key):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(location(key), local_files_only=True,
                                        trust_remote_code=False, padding_side="left")
    if not tok.chat_template or tok.pad_token_id != 151643 or tok.eos_token_id != 151645:
        raise ValueError("Unexpected tokenizer template or special tokens")
    return tok


def sync(rt):
    if rt["device"] == "cuda":
        import torch
        torch.cuda.synchronize()


def release():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load(key, rt):
    import torch
    from transformers import AutoModelForCausalLM
    dtype = dict(fp32=torch.float32, bf16=torch.bfloat16, fp16=torch.float16)[rt["precision"]]
    options = dict(local_files_only=True, trust_remote_code=False, use_safetensors=True,
                   dtype=dtype, device_map={"": rt["device"]})
    if rt["bits"]:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=rt["bits"] == 4, load_in_8bit=rt["bits"] == 8,
            bnb_4bit_compute_dtype=dtype)
    sync(rt)
    start = perf_counter()
    tok = tokenizer(key)
    model = AutoModelForCausalLM.from_pretrained(location(key), **options).eval()
    sync(rt)
    return model, tok, dict(load_s=perf_counter()-start, parameter_count=model.num_parameters(),
                            disk_bytes=sum((location(key)/f).stat().st_size for f in files(key)),
                            generation_defaults=model.generation_config.to_json_string(use_diff=False))
