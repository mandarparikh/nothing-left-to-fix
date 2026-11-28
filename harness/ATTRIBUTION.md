# Attribution

The weight-editing harness used for the WSP runs is adapted from XLRA/weight-space-coding
(https://github.com/XLRA/weight-space-coding, commit abeccb2e0266219e6915a43ae9f4b580a6661993),
which recreates Experiment 8 of Takehi, Teoh, Zhang and Khattab, "Sparks of Weight-Space
Programming" (2026). Credit for the method and the harness design goes to those authors.

The upstream repository has **no LICENSE file**, so its code is under default copyright.
The files copied or adapted from it are therefore **not included** in this repository; they will
be added if the upstream author grants permission. This file documents every change made to them.

## What is and is not in this folder

Included (this project's own code): `box.py` (the driver's Modal Sandbox client), `cli_backends.py`
(the Codex CLI backend for the second editor, and a Gemini CLI backend not used for any reported run)
and `sandbox_start.sh`. They need the withheld files to run.

Not included (copied or adapted from XLRA at abeccb2): `driver.py`, `gpu_server.py`, `grade.py`,
`grade_run.py`, `kernel_prelude.py`, `kernel_server.py`, `wsp_ext.py`, `prompt.txt` (benchmark parts
removed), and `kernel_client.py` and `box_util.py`, which are ours but contain a few lines from XLRA's
harness. All of `harness_xlra/` (below) is also not included.

## Changes made to XLRA's harness (harness/)

Docker, runuser, GPU locks, Colab and the panel are replaced by one Modal Sandbox per run (see
`src/wsp_modal.py`); the subject is Qwen3.5-0.8B-Base with plain code completion (no chat template,
no thinking); every benchmark leak is removed (MBPP practice set, MBPP panel, the example evaluation
prompt, run briefs, and the benchmark description in prompt.txt); practice problems are APPS
call-based problems (`src/practice.py`).

## harness_xlra/ (XLRA-setup comparison run)

`harness_xlra/` restores XLRA's pilot-10 setup for one deliberately leaky comparison run. Files copied
from XLRA/weight-space-coding at commit **a27fd4b094d5aaeb1509b1e64db978ee5d3a1c9b** (the harness
their pilot-10 ran with; same licence situation as above, no LICENSE file):

| harness_xlra/ | From XLRA (a27fd4b) | Changed |
|---|---|---|
| prompt.txt | harness/prompt.txt | no |
| gpu_server.py | harness/gpu_server.py | vLLM GPU-memory share read from $WSP_GPU_MEMORY (was 0.62) |
| grade.py | scripts/grade.py | no |
| grade_run.py, kernel_prelude.py, kernel_server.py, wsp_ext.py | harness/ | no |
| prep_practice.py | scripts/prep_practice.py | input/output paths settable by env |
| eval_prompt_format.txt | baseline/eval_prompt_format.txt | no |
| driver.py | harness/driver.py | our Modal port (harness/driver.py) with XLRA's editor-facing parts restored: prompt fill, validate, describe, paired, handoff and kernel messages |
| box.py, box_util.py, sandbox_start.sh, kernel_client.py | ours (harness/; box_util.py and kernel_client.py contain a few XLRA lines) | GPU-server environment only |

The practice set is not in XLRA's repository; `src/xlra_practice.py` rebuilds it with their
`prep_practice.py` and grader from public MBPP, APPS and MBPP+ data.

## XLRA-settings grader (src/xlra_eval.py, not included)

`src/xlra_eval.py` runs XLRA's `harness/grade.py` and `harness/grade_run.py` (commit abeccb2) unchanged, mounted
into the Modal image from a separate local clone of XLRA's repository; they are not copied into this repository.
It re-implements a few lines of XLRA's `eval/evaluate.py` (`prepare_code`, `mbpp_entry`, the instruction text) and
`eval/eval_gen.py` (`seed_for`, sampling settings), so it is not included either. Its settings are in
`configs/xlra_eval.yaml`.
