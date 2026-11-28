"""Build the WSP practice set (DESIGN.md #15): APPS call-based problems, decontaminated.

    modal run src/practice.py::main

Each problem becomes a signature + docstring prompt, the same completion format the benchmarks
use, so the editor practises on what it is measured on. Its tests become assert statements that
compare the way APPS's own checker does. A problem is kept only if one of its reference solutions
passes its tests (harness/grade.py, run as an unprivileged user) and none of its text shares a
13-token sequence with HumanEval+ or MBPP+ (the earlier NCM data pipeline's rule, with Qwen's tokenizer).
Settings: configs/practice.yaml. Output: code-wsp-vol:/practice/.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import modal

from modal_app import REPO, app, image, volume

practice_image = image.add_local_dir(REPO / "harness", "/root/harness")
secrets = [modal.Secret.from_name("huggingface")]
BASE = 1_000_003

# Defined before every test runs. Mirrors APPS's call-based checker: tuples count as lists, and an
# expected value wrapped in a one-item list also matches the unwrapped output.
TEST_SETUP = '''import json as _json
def _apps_eq(out, exp):
    if isinstance(out, tuple):
        out = list(out)
    if out == exp:
        return True
    if isinstance(exp, list) and exp and out == exp[0]:
        return True
    try:
        if isinstance(out[0], tuple) and [list(x) for x in out] == exp[0]:
            return True
    except Exception:
        pass
    return False
'''
SIGNATURE = re.compile(r"^def\s+([A-Za-z_]\w*)\s*\(.*\)\s*(->[^:]+)?:\s*$")


def load_cfg():
    import yaml

    return yaml.safe_load(Path("/root/configs/practice.yaml").read_text())


# --- The 13-gram rule of the earlier NCM data pipeline, with Qwen's tokenizer ---

def ngram_hashes(ids, n):
    import numpy as np

    a = np.asarray(ids, dtype=np.uint64)
    if len(a) < n:
        return np.zeros(0, dtype=np.uint64)
    w = np.lib.stride_tricks.sliding_window_view(a, n)
    powers = np.array([BASE**k % 2**64 for k in range(n)], dtype=np.uint64)
    return (w * powers).sum(axis=1)


def whitespace_table(tok):
    import numpy as np

    table = np.zeros(len(tok), dtype=bool)
    for i in range(len(tok)):
        table[i] = tok.decode([i]).isspace()
    return table


def content_ids(ids, table):
    import numpy as np

    a = np.asarray(ids, dtype=np.int64)
    return a[~table[a]]


def benchmark_texts():
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    texts = []
    for problems in (get_human_eval_plus(), get_mbpp_plus()):
        for p in problems.values():
            for key in ("prompt", "canonical_solution", "test", "contract", "base_input", "atol"):
                value = p.get(key)
                if isinstance(value, str) and value.strip():
                    texts.append(value)
    return texts


# --- APPS rows to practice problems ---

def docstring_prompt(signature, question):
    """def line + docstring, as src/eval.py model_prompt builds MBPP+ prompts."""
    text = question.strip().replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    lines = [l.rstrip() for l in text.split("\n")]
    return signature + '\n    """' + "\n    ".join(lines).rstrip() + '\n    """\n'


def convert(row, cfg, stats):
    try:
        io = json.loads(row["input_output"]) if row.get("input_output") else None
    except ValueError:  # includes JSONDecodeError and integers over Python's 4,300-digit limit
        stats["dropped_unparsable_tests"] += 1
        io = None
    if not io or not io.get("fn_name"):
        return None
    stats["call_based"] += 1
    starter = row.get("starter_code") or ""
    if re.search(r"^\s*class\s", starter, re.M):
        stats["dropped_class_starter"] += 1  # LeetCode-style methods: not the benchmark's format
        return None
    sig = next((l.rstrip() for l in starter.splitlines() if SIGNATURE.match(l.rstrip())), None)
    fn = io["fn_name"]
    if sig is None or SIGNATURE.match(sig).group(1) != fn:
        stats["dropped_no_matching_signature"] += 1
        return None
    ins, outs = io.get("inputs") or [], io.get("outputs") or []
    if not ins or len(ins) != len(outs) or not all(isinstance(x, list) for x in ins):
        stats["dropped_bad_tests"] += 1
        return None
    if len(ins) < cfg["min_tests"]:  # weak tests give the editor noisy feedback (DESIGN.md #15)
        stats["dropped_too_few_tests"] += 1
        return None
    ins, outs = ins[: cfg["max_tests"]], outs[: cfg["max_tests"]]
    tests = [f"assert _apps_eq({fn}(*_json.loads({json.dumps(i)!r})), _json.loads({json.dumps(o)!r}))"
             for i, o in zip(ins, outs)]
    if sum(len(t) for t in tests) > cfg["max_io_bytes"]:
        stats["dropped_tests_too_big"] += 1
        return None
    try:
        sols = json.loads(row["solutions"]) if row.get("solutions") else []
    except ValueError:
        sols = []
    if not sols:
        stats["dropped_no_solution"] += 1
        return None
    return {
        "id": f"apps/{row['_split']}/{row.get('problem_id', row.get('id'))}", "source": "apps", "split": row["_split"],
        "difficulty": row.get("difficulty") or "unknown", "problem": docstring_prompt(sig, row["question"]),
        "test_format": "function", "entry_point": fn, "tests": tests, "test_setup": TEST_SETUP,
        "_solutions": sols[: cfg["max_reference_tries"]], "_question": row["question"], "_starter": starter,
    }


@app.function(image=practice_image, cpu=16.0, memory=32768, timeout=7200, secrets=secrets)
def build() -> dict:
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root/src")
    sys.path.insert(0, "/root/harness")
    import grade  # noqa: E402  (XLRA's sandboxed grader: code runs as uid 65534 with limits)
    from jobs import Job  # noqa: E402

    cfg = load_cfg()
    job = Job("practice", volume, every=60)
    try:
        job.beat("start", force=True)
        stats = Counter()
        rows = []
        for fn in cfg["apps_files"]:
            path = hf_hub_download(cfg["apps_repo"], fn, repo_type="dataset", revision=cfg["apps_revision"])
            split = fn.split(".")[0]
            for line in open(path):
                r = json.loads(line)
                r["_split"] = split
                stats[f"apps_{split}_rows"] += 1
                rows.append(r)
        cands = [p for p in (convert(r, cfg, stats) for r in rows) if p]
        stats["candidates"] = len(cands)
        job.beat("references", force=True, candidates=len(cands))

        def with_reference(p):
            for s in p["_solutions"]:
                if grade.grade_code(p, s)["status"] == "pass":
                    return s
            return None

        with ThreadPoolExecutor(16) as ex:
            refs = list(ex.map(with_reference, cands))
        kept = []
        for p, ref in zip(cands, refs):
            if ref is None:
                stats["dropped_no_passing_reference"] += 1
            else:
                p["reference"] = ref
                kept.append(p)
        job.beat("decontaminate", force=True, with_reference=len(kept))

        tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
        tok.model_max_length = 10**12
        table = whitespace_table(tok)
        n = cfg["ngram"]
        block = np.unique(np.concatenate([ngram_hashes(content_ids(tok.encode(t), table), n)
                                          for t in benchmark_texts()]))
        stats["blocked_ngrams"] = int(len(block))
        clean = []
        for p in kept:
            text = "\n".join([p["_question"], p["_starter"], p["reference"], *p["tests"]])
            h = ngram_hashes(content_ids(tok.encode(text), table), n)
            at = np.minimum(np.searchsorted(block, h), len(block) - 1)
            if len(h) and (block[at] == h).any():
                stats["dropped_contaminated"] += 1
                continue
            clean.append({k: v for k, v in p.items() if not k.startswith("_")})
        stats["final"] = len(clean)
        by = Counter(f"{p['split']}/{p['difficulty']}" for p in clean)

        out = Path(cfg["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "apps_call.jsonl", "w") as f:
            for p in clean:
                f.write(json.dumps(p) + "\n")
        summary = {"stats": dict(stats), "by_split_difficulty": dict(sorted(by.items())),
                   "needs_kodcode": len(clean) < cfg["min_problems"], "config": cfg}
        (out / "stats.json").write_text(json.dumps(summary, indent=1))
        job.done(**summary)
        return summary
    except BaseException:
        job.error()
        raise


@app.local_entrypoint()
def main():
    print(json.dumps(build.remote(), indent=1))
