"""Greedy local generation, transparent extraction, batch instrumentation."""
import re
from time import perf_counter

import psutil

from . import models
from .prompts import render


def extract(raw, tagged):
    text = raw.strip()
    flags = []
    method = "plain"
    matches = re.findall(r"<CORRECTION>(.*?)</CORRECTION>", text, flags=re.S)
    if len(matches) == 1 and text.count("<CORRECTION>") == text.count("</CORRECTION>") == 1:
        if not tagged:
            flags.append("unexpected_tags")
        if text != f"<CORRECTION>{matches[0]}</CORRECTION>":
            flags.append("extra_text")
        text, method = matches[0].strip(), "single_correction"
    elif re.search(r"</?correction\b", text, re.I):
        flags.append("malformed_tags")
    elif tagged:
        flags.append("missing_tags")
    if not text:
        flags.append("empty")
    if "\n" in text or chr(96)*3 in text or re.search(r"^(?:here is|explanation|translation|output):?", text, re.I):
        flags.append("possible_extra_text")
    if re.search(r"(.{12,})\1\1", text):
        flags.append("possible_repetition")
    return text, method, flags


def infer(model, tok, spec, texts, rt):
    import torch

    def stamp():
        models.sync(rt)
        return perf_counter()

    cuda = rt["device"] == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = stamp()
    prompts = [render(tok, spec, t) for t in texts]
    rendered = stamp()
    inputs = tok(prompts, padding=True, truncation=False, add_special_tokens=False,
                 return_tensors="pt").to(rt["device"])
    lengths = inputs["attention_mask"].sum(dim=1).tolist()
    width = inputs["input_ids"].shape[1]
    params = rt["generation"]
    if width + params["max_new_tokens"] > model.config.max_position_embeddings:
        raise ValueError(f"Context overflow: {width} input + {params['max_new_tokens']} reserved. "
                         "Nothing truncated. Reduce the budget or choose another condition.")
    tokenized = stamp()
    with torch.inference_mode():
        ids = model.generate(**inputs, **params)
    generated = stamp()
    rows = []
    extraction = 0.
    for prompt, length, seq in zip(prompts, lengths, ids[:, width:].tolist()):
        end = next((i for i, t in enumerate(seq) if t in params["eos_token_id"]), None)
        truncated = end is None and len(seq) >= params["max_new_tokens"]
        output = seq if end is None else seq[:end]
        raw = tok.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        before = perf_counter()
        pred, method, flags = extract(raw, spec["model"] == "corrector")
        if truncated:
            flags.append("truncated")
        if spec["system"][:40] in raw or "<|im_start|>" in raw:
            flags.append("possible_echo")
        rows.append(dict(prompt=prompt, raw_response=raw, prediction=pred, extraction=method,
                         flags=flags, input_tokens=length, output_tokens=len(output)+int(end is not None),
                         input_truncated=False, truncated=truncated, eos_id=None if end is None else seq[end],
                         status="empty" if not pred else "truncated" if truncated else "generated"))
        extraction += perf_counter()-before
    finish = stamp()
    n = len(rows)
    stats = dict(batch_size=n, prompt_s=(rendered-start)/n, tokenize_s=(tokenized-rendered)/n,
                 generate_s=(generated-tokenized)/n, decode_s=(finish-generated-extraction)/n,
                 extract_s=extraction/n, latency_s=(finish-start)/n, batch_s=finish-start,
                 tokens_s=sum(r["output_tokens"] for r in rows)/max(generated-tokenized, 1e-9),
                 peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None,
                 rss_mib=psutil.Process().memory_info().rss/2**20)
    return [dict(row, **stats) for row in rows]


def smoke(specs, texts, rt):
    """Manual sentences, no dataset scoring and no stored predictions."""
    for key in dict.fromkeys(s["model"] for s in specs):
        models.fingerprint(key)
        model, tok, metadata = models.load(key, rt)
        try:
            for spec in specs:
                if spec["model"] == key:
                    for text in texts:
                        yield dict(label=spec["label"], input=text, load_s=metadata["load_s"],
                                   **infer(model, tok, spec, [text], rt)[0])
        finally:
            del model, tok
            models.release()
