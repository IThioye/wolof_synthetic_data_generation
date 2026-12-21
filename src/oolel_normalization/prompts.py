"""Versioned system prompts. Demonstrations are a single delimited context block."""
from .config import CONFIG, MODELS, digest, read
from .data import demos


def template(name):
    return (CONFIG / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


def specifications(frames, phase, ids=None, seeds=None, instruction=None):
    matrix = read(CONFIG / "matrix.json")
    cases = matrix[phase]
    seeds = matrix["seeds"] if seeds is None else seeds
    if not seeds or len(set(seeds)) != len(seeds) or not all(type(s) is int for s in seeds):
        raise ValueError("Supply unique integer seeds")
    if ids is None:
        ids = list(cases)
    if not ids or set(ids) - cases.keys() or len(set(ids)) != len(ids):
        raise ValueError(f"Choose unique experiments from {list(cases)}")
    if instruction is not None and (phase != "phase_1" or not instruction.strip()):
        raise ValueError("Only Phase 1 allows custom instructions")
    specs = []
    for case in ids:
        model, rules, shots = cases[case]
        if model not in MODELS or type(rules) is not bool or shots not in (0, 5, 10):
            raise ValueError(case)
        base = template(model) if phase == "phase_0" else instruction or template("controlled")
        if phase == "phase_1" and model == "corrector":
            base += "\n" + template("tags")
        for seed in seeds if shots else [None]:
            examples = demos(frames["train"], frames["dev"], seed, shots)
            system = base
            if rules:
                system += "\n\n" + template("rules_v1")
            if examples:
                system += "\n\nExamples (informal → standard):"
                for ex in examples:
                    target = ex["target"]
                    if model == "corrector":
                        target = f"<CORRECTION>{target}</CORRECTION>"
                    system += f"\nInput: {ex['source']}\nOutput: {target}"
            specs.append(dict(case=case, model=model, rules=rules, rule_version="v1" if rules else None,
                              shots=shots, seed=seed, demonstrations=examples, system=system,
                              prompt_hash=digest(system), model_info=MODELS[model],
                              tokenizer_revision=MODELS[model]["revision"],
                              label=case if seed is None else f"{case}_{seed}"))
    return specs


def render(tok, spec, text):
    return tok.apply_chat_template([{"role": "system", "content": spec["system"]},
                                    {"role": "user", "content": text}],
                                   tokenize=False, add_generation_prompt=True)
