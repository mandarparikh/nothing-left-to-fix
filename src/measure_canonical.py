"""Longest canonical solution body in Qwen tokens (to check the max-new-tokens cap). CPU only.

    modal run src/measure_canonical.py::main
"""
from modal_app import BASE_MODEL, app, modal


@app.function(cpu=2.0, memory=4096, timeout=600, secrets=[modal.Secret.from_name("huggingface")])
def measure():
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    out = {}
    for name, probs in (("humaneval+", get_human_eval_plus()), ("mbpp+", get_mbpp_plus())):
        lens = sorted(len(tok.encode(p["canonical_solution"])) for p in probs.values())
        n = len(lens)
        out[name] = {"n": n, "median": lens[n // 2], "p95": lens[int(n * 0.95)], "p99": lens[int(n * 0.99)], "max": lens[-1]}
    return out


@app.local_entrypoint()
def main():
    import json
    print(json.dumps(measure.remote(), indent=1))
