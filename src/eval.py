"""Grade one arm on HumanEval+ and MBPP+: sample with vLLM, grade with EvalPlus, raw and cut views.

    modal run src/eval.py::sanity                         canonical solutions through our grader
    modal run src/eval.py::arm --name base --model base --decoding base
    modal run src/eval.py::arm --name fixes --model base --decoding fixes
    modal run src/eval.py::arm --name sft_s1 --model /vol/sft/seed1/final --decoding base
    modal run src/eval.py::compare --a base --b fixes      paired bootstrap, every view
    modal run src/eval.py::arm --name post --model /vol/models/qwen3.5-0.8b-post \
        --tokenizer /vol/models/qwen3.5-0.8b-post --decoding base      (XLRA add-on, option 2b)

Settings come from configs/eval.yaml (the values fixed in advance) and are saved beside each result.
Generated code runs only in `grade`, which has no secrets attached.
Outputs: /vol/results/<name>/  and job markers in /vol/runs/eval_<name>/.
"""

import json
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import modal

from modal_app import BASE_MODEL, VOL, app, image, volume

with image.imports():
    import numpy as np
    import yaml

RESULTS = Path(VOL) / "results"
BASE_DIR = f"{VOL}/hf_cache/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
secrets = [modal.Secret.from_name("huggingface")]


def load_cfg():
    return yaml.safe_load(Path("/root/configs/eval.yaml").read_text())


def load_problems(dataset):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    return get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()


# --- Prompt format, the same as the earlier NCM code-eval harness (canonical: 99.39% / 99.74% / 99.47%) ---

def cut_at_function_end(text):
    """Keep the function body: stop at the first non-blank line that isn't indented."""
    kept = []
    for line in text.split("\n"):
        if line.strip() and not line[0].isspace():
            break
        kept.append(line)
    return "\n".join(kept).rstrip() + "\n"


def mbpp_signature(problem):
    name = re.escape(problem["entry_point"])
    found = re.search(rf"^def\s+{name}\s*\(.*?\)\s*(->[^:\n]+)?:", problem["canonical_solution"], re.M | re.S)
    return found.group(0) if found else None


def model_prompt(problem, dataset):
    if dataset == "humaneval":
        return problem["prompt"].lstrip()
    signature = mbpp_signature(problem) or f"def {problem['entry_point']}(*args):"
    lines = problem["prompt"].strip().strip('"').strip().split("\n")
    return signature + '\n    """' + "\n    ".join(lines) + '\n    """\n'


def full_solution(problem, dataset, completion):
    if dataset == "humaneval":
        return problem["prompt"] + completion
    return problem["prompt"] + model_prompt(problem, dataset) + completion


# --- Generation ---

def gpu_used_gb():
    """Device-wide GPU memory in use. vLLM's model lives in another process, so torch's counters read 0."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.split()[0]) / 1024


@app.function(gpu="H100", cpu=4.0, memory=32768, timeout=4 * 3600, secrets=secrets)
def generate(name: str, model: str, decoding: str, limit: int = 0, tokenizer: str = "") -> dict:
    """Sample every problem `samples` times; write raw and cut solution files per benchmark."""
    from vllm import LLM, SamplingParams

    from jobs import Job

    volume.reload()
    cfg = load_cfg()
    dec = cfg["arms"][decoding]
    job = Job(f"eval_{name}", volume)
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    try:
        model_dir = BASE_DIR if model == "base" else model
        # tokenizer: Base's unless given (the post-trained Qwen3.5-0.8B has its own, which differs; XLRA add-on)
        tok_dir = tokenizer or BASE_DIR
        llm = LLM(model=model_dir, tokenizer=tok_dir, dtype="bfloat16", seed=cfg["seed"],
                  max_model_len=2048, gpu_memory_utilization=0.85, language_model_only=True)
        params = SamplingParams(n=cfg["samples"], temperature=cfg["temperature"], top_p=cfg["top_p"],
                                max_tokens=cfg["max_new_tokens"], presence_penalty=dec["presence_penalty"],
                                stop=dec["stop"] or None, seed=cfg["seed"])
        stats = {}
        for dataset in cfg["benchmarks"]:
            problems = load_problems(dataset)
            tasks = list(problems)[: limit or None]
            t0 = time.time()
            outputs = llm.generate([model_prompt(problems[t], dataset) for t in tasks], params)
            job.beat(dataset, force=True, seconds=time.time() - t0)
            files = {v: open(out / f"{dataset}.{v}.jsonl", "w") for v in cfg["views"]}
            hit_cap = n_out = tokens = 0
            for task, o in zip(tasks, outputs):
                for c in o.outputs:
                    n_out += 1
                    tokens += len(c.token_ids)
                    hit_cap += c.finish_reason == "length"
                    text = c.text
                    files["raw"].write(json.dumps({"task_id": task, "completion": text,
                                                   "solution": full_solution(problems[task], dataset, text)}) + "\n")
                    body = cut_at_function_end(text)
                    files["cut"].write(json.dumps({"task_id": task, "completion": body,
                                                   "solution": full_solution(problems[task], dataset, body)}) + "\n")
            for f in files.values():
                f.close()
            stats[dataset] = {"samples": n_out, "hit_cap_rate": hit_cap / n_out, "mean_tokens": tokens / n_out,
                              "seconds": time.time() - t0}
        meta = {"name": name, "model": model_dir, "tokenizer": tok_dir, "decoding": decoding, "decoding_settings": dec,
                "eval_cfg": cfg, "gpu_peak_gb": gpu_used_gb(), "generation": stats}
        (out / "generation.json").write_text(json.dumps(meta, indent=1))
        volume.commit()
        return meta
    except Exception:
        job.error()
        raise


# --- Grading (runs model-written code: no secrets) ---

@app.function(cpu=8.0, memory=16384, timeout=4 * 3600)
def grade(name: str, dataset: str, view: str) -> dict:
    volume.reload()
    path = RESULTS / name / f"{dataset}.{view}.jsonl"
    result = subprocess.run(
        [sys.executable, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", str(path),
         "--parallel", "8", "--i_just_wanna_run", "True"],
        capture_output=True, text=True, input="y\n",
    )
    report_path = path.with_name(path.stem + "_eval_results.json")
    if result.returncode != 0 or not report_path.exists():
        print(result.stdout[-2000:], result.stderr[-2000:])
        raise RuntimeError(f"EvalPlus failed for {path}")
    report = json.loads(report_path.read_text())
    per_problem = {}
    for task, runs in report["eval"].items():
        n = len(runs)
        base = sum(r.get("base_status") == "pass" for r in runs)
        plus = sum(r.get("base_status") == "pass" and r.get("plus_status") == "pass" for r in runs)
        per_problem[task] = {"n": n, "base": base / n, "plus": plus / n}
    summary = {"name": name, "dataset": dataset, "view": view, "problems": len(per_problem),
               "pass1_plus": float(np.mean([p["plus"] for p in per_problem.values()])),
               "pass1_base": float(np.mean([p["base"] for p in per_problem.values()]))}
    (RESULTS / name / f"{dataset}.{view}.per_problem.json").write_text(json.dumps(per_problem))
    (RESULTS / name / f"{dataset}.{view}.summary.json").write_text(json.dumps(summary, indent=1))
    volume.commit()
    return summary


@app.function(cpu=1.0, memory=2048, timeout=600)
def finish(name: str, summaries: list) -> dict:
    """Combined score over all 542 problems per view, and the DONE marker."""
    from jobs import Job

    volume.reload()
    meta = json.loads((RESULTS / name / "generation.json").read_text())
    combined = {}
    for view in ("raw", "cut"):
        scores = []
        for s in summaries:
            if s["view"] == view:
                pp = json.loads((RESULTS / name / f"{s['dataset']}.{view}.per_problem.json").read_text())
                scores += [p["plus"] for p in pp.values()]
        combined[view] = {"problems": len(scores), "pass1_plus": float(np.mean(scores))}
    result = {"name": name, "combined": combined, "per_benchmark": summaries, "generation": meta["generation"],
              "gpu_peak_gb": meta["gpu_peak_gb"]}
    (RESULTS / name / "result.json").write_text(json.dumps(result, indent=1))
    Job(f"eval_{name}", volume).done(**result)
    return result


@app.local_entrypoint()
def arm(name: str, model: str, decoding: str, limit: int = 0, tokenizer: str = ""):
    """limit > 0 = smoke test: sample only the first `limit` problems, skip grading."""
    meta = generate.remote(name, model, decoding, limit, tokenizer)
    print(json.dumps(meta["generation"], indent=1), "gpu peak GB", round(meta["gpu_peak_gb"], 1))
    if limit:
        return
    combos = [(name, d, v) for d in ("humaneval", "mbpp") for v in ("raw", "cut")]
    summaries = list(grade.starmap(combos))
    print(json.dumps(finish.remote(name, summaries), indent=1))


# --- Sanity: canonical solutions through the same grader ---

@app.function(cpu=2.0, memory=8192, timeout=1800)
def write_canonical() -> list:
    out = RESULTS / "sanity_canonical"
    out.mkdir(parents=True, exist_ok=True)
    for dataset in ("humaneval", "mbpp"):
        problems = load_problems(dataset)
        with open(out / f"{dataset}.cut.jsonl", "w") as f:
            for task, p in problems.items():
                sol = p["prompt"] + p["canonical_solution"]
                if dataset == "mbpp":  # our rebuilt format, where the solution is one plain function
                    sig = mbpp_signature(p)
                    canon = p["canonical_solution"].strip()
                    if sig and canon.startswith(sig):
                        body = textwrap.indent(textwrap.dedent(canon[len(sig):].lstrip("\n").expandtabs(4)), "    ")
                        if cut_at_function_end(body).strip() == body.strip():
                            sol = full_solution(p, dataset, body)
                f.write(json.dumps({"task_id": task, "solution": sol}) + "\n")
    volume.commit()
    return [("sanity_canonical", d, "cut") for d in ("humaneval", "mbpp")]


@app.local_entrypoint()
def sanity():
    for s in grade.starmap(write_canonical.remote()):
        print(json.dumps(s))


# --- Paired bootstrap (DESIGN #10) ---

@app.function(cpu=2.0, memory=4096, timeout=1200)
def compare_remote(a: str, b: str) -> dict:
    volume.reload()
    cfg = load_cfg()["comparison"]
    rng = np.random.default_rng(0)
    out = {}
    for view in ("cut", "raw"):
        diffs = {}
        for dataset in ("humaneval", "mbpp"):
            pa = json.loads((RESULTS / a / f"{dataset}.{view}.per_problem.json").read_text())
            pb = json.loads((RESULTS / b / f"{dataset}.{view}.per_problem.json").read_text())
            diffs[dataset] = np.array([pb[t]["plus"] - pa[t]["plus"] for t in sorted(pa)])
        diffs["combined"] = np.concatenate([diffs["humaneval"], diffs["mbpp"]])
        lo_q, hi_q = (1 - cfg["interval"]) / 2, 1 - (1 - cfg["interval"]) / 2
        for key, d in diffs.items():
            boots = d[rng.integers(0, len(d), (cfg["resamples"], len(d)))].mean(axis=1)
            lo, hi = np.quantile(boots, [lo_q, hi_q])
            out[f"{view}/{key}"] = {"diff_points": float(100 * d.mean()), "ci": [float(100 * lo), float(100 * hi)],
                                    "real": bool(lo > 0 or hi < 0)}
    (RESULTS / f"compare_{a}_vs_{b}.json").write_text(json.dumps(out, indent=1))
    volume.commit()
    return out


@app.local_entrypoint()
def compare(a: str, b: str):
    print(json.dumps(compare_remote.remote(a, b), indent=1))
