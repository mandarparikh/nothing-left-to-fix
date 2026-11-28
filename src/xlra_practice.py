"""Rebuild XLRA's practice set (their pilot-10's /practice) on Modal, for the XLRA add-on (option 3).

XLRA did not publish the practice files, only the script that builds them (harness_xlra/prep_practice.py,
from their commit a27fd4b) and its inputs, public datasets:
  MBPP (google-research-datasets/mbpp, full: train, validation, prompt, test)
  APPS train (codeparrot/apps, train.jsonl)
  MBPP+ (evalplus/mbppplus), whose task ids are held out
Steps, as their script's docstring describes: build candidates, grade each reference solution with their
grader (harness_xlra/grade.py, in a function with no network and no volume), keep those that pass.
References that time out are graded once more on their own (their speed depends on the machine).
The grading image matches XLRA's wsp-runtime:1 package set (vLLM + pandas, scipy, scikit-learn).
The result is checked against what pilot-10's prompt states (319 MBPP; 1,400 APPS: 34 introductory,
1,077 interview, 289 competition) and row by row against XLRA's published baseline/problems.jsonl.

    modal run src/xlra_practice.py        -> code-wsp-vol:/xlra/practice/final/{mbpp,apps}_practice.jsonl
"""

import json
import os
import subprocess

import modal

from modal_app import REPO, _requirements, app, volume

XLRA = "/root/harness_xlra"
# XLRA graded in wsp-runtime:1, the vLLM image plus pandas, scipy and scikit-learn (their harness/Dockerfile);
# some APPS references import scipy. Same pins as our WSP Sandbox image (src/wsp_modal.py).
ximage = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*_requirements())
    .uv_pip_install("scipy==1.18.1", "scikit-learn==1.9.1", "pandas==3.1.1")
    .add_local_python_source("modal_app", "jobs")
    .add_local_dir(REPO / "harness_xlra", XLRA)
)
OUT = "/vol/xlra/practice"
HF = "https://huggingface.co/datasets"
# Revisions current on 2026-11-27 (last changed 2022-2024, so the ones XLRA downloaded in early November).
SOURCES = {
    "mbpp_{s}.parquet": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
                         "full/{s}-00000-of-00001.parquet"),
    "apps_train.jsonl": ("codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1", "train.jsonl"),
    "mbppplus.parquet": ("evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
                         "data/test-00000-of-00001-d5781c9c51e02795.parquet"),
}
EXPECTED = {"mbpp": {"basic": 319}, "apps": {"introductory": 34, "interview": 1077, "competition": 289}}


def _env():
    return {**os.environ, "XLRA_RAW": f"{OUT}/raw", "XLRA_OUT": OUT, "XLRA_MBPPPLUS": f"{OUT}/raw/mbppplus.parquet"}


@app.function(image=ximage, cpu=2.0, memory=8192, timeout=1800)
def build() -> dict:
    """Download the inputs and run prep_practice.py (build): candidates and their reference 'answers'."""
    import urllib.request

    os.makedirs(f"{OUT}/raw", exist_ok=True)
    for name, (repo, rev, path) in SOURCES.items():
        for s in (["train", "validation", "prompt", "test"] if "{s}" in name else [""]):
            dest = f"{OUT}/raw/{name.format(s=s)}"
            if not os.path.exists(dest):
                urllib.request.urlretrieve(f"{HF}/{repo}/resolve/{rev}/{path.format(s=s)}", dest)
    r = subprocess.run(["python3", f"{XLRA}/prep_practice.py"], env=_env(), capture_output=True, text=True)
    print(r.stdout, r.stderr[-3000:])
    r.check_returncode()
    volume.commit()
    return {"candidates": open(f"{OUT}/candidates.jsonl").read(), "refgen": open(f"{OUT}/candidates_refgen.jsonl").read()}


@app.function(image=ximage, cpu=12.0, memory=32768, timeout=3 * 3600, block_network=True, volumes={})
def grade_refs(candidates: str, refgen: str) -> str:
    """XLRA's grader (python3 grade.py problems.jsonl gen.jsonl > graded.jsonl) on the reference solutions.
    Runs dataset code: no network, no volume; the grader runs each program as uid 65534."""
    os.makedirs("/tmp/x", exist_ok=True)
    open("/tmp/x/candidates.jsonl", "w").write(candidates)
    open("/tmp/x/refgen.jsonl", "w").write(refgen)
    r = subprocess.run(["python3", "-W", "ignore", f"{XLRA}/grade.py", "/tmp/x/candidates.jsonl", "/tmp/x/refgen.jsonl"],
                       capture_output=True, text=True, cwd="/tmp", env={**os.environ, "PYTHONPATH": XLRA})
    print(r.stderr[-6000:])
    r.check_returncode()
    return r.stdout


@app.function(image=ximage, cpu=2.0, memory=8192, timeout=1800)
def finalize(graded: str, baseline: str) -> dict:
    """prep_practice.py --finalize, then the checks against pilot-10's counts and XLRA's baseline rows."""
    open(f"{OUT}/candidates_refgraded.jsonl", "w").write(graded)
    r = subprocess.run(["python3", f"{XLRA}/prep_practice.py", "--finalize"], env=_env(), capture_output=True, text=True)
    print(r.stdout, r.stderr[-3000:])
    r.check_returncode()
    stats = json.load(open(f"{OUT}/final/stats.json"))
    rows = {}
    for src in ("mbpp", "apps"):
        for line in open(f"{OUT}/final/{src}_practice.jsonl"):
            p = json.loads(line)
            rows[p["id"]] = p
    base = [json.loads(l) for l in baseline.splitlines() if l.strip()]
    in_final = [b for b in base if b["id"] in rows]
    identical = sum(rows[b["id"]] == b for b in in_final)
    not_in = sorted({(b["source"], b["split"]) for b in base if b["id"] not in rows})
    volume.commit()
    return {"stats": stats, "counts_match": stats == EXPECTED, "baseline_rows": len(base),
            "baseline_rows_in_practice": len(in_final), "identical": identical,
            "baseline_rows_not_in_practice_by_source_split": not_in,
            "baseline_missing_count": len(base) - len(in_final)}


@app.local_entrypoint()
def main():
    b = build.remote()
    graded = grade_refs.remote(b["candidates"], b["refgen"])
    # A reference that ran past grade.py's time limit (6 s per stdio test) depends on the machine's speed:
    # grade those once more, on their own (2026-11-27: apps/718 passed in one full grading, timed out in another).
    rows = [json.loads(l) for l in graded.splitlines() if l.strip()]
    slow = {r["id"] for r in rows if r["status"] == "timeout"}
    if slow:
        again = grade_refs.remote("".join(l + "\n" for l in b["candidates"].splitlines() if json.loads(l)["id"] in slow),
                                  "".join(l + "\n" for l in b["refgen"].splitlines() if json.loads(l)["id"] in slow))
        redo = {json.loads(l)["id"]: l for l in again.splitlines() if l.strip()}
        print("timeouts graded again:", {k: json.loads(v)["status"] for k, v in redo.items()})
        graded = "".join(redo.get(r["id"], json.dumps(r)) + "\n" for r in rows)
    res = finalize.remote(graded, open(os.path.expanduser("~/xlra/weight-space-coding/baseline/problems.jsonl")).read())
    print(json.dumps(res, indent=1))
