# Nothing Left to Fix: Weight-Space Programming on a Base Code Model

Code, configurations and results for the paper. The study compares three ways to improve Qwen3.5-0.8B-Base on
HumanEval+ and MBPP+ (542 problems, pass@1 on the plus tests, temperature 0.2, 10 samples per problem): decoding
fixes (presence penalty 1.5 and stop sequences), supervised fine-tuning (SFT) on 500k Python docstring-to-body pairs,
and weight-space programming (WSP), in which a frontier model reads and directly edits the model's weights over 20
forward passes. With answers cut at the end of the function, Base scores 26.46% combined; the decoding fixes change
that by −1.03 points [−2.29, +0.20] (on raw answers they add +15.68, almost all from stopping runaway output), and SFT
teaches stopping but costs 3.38 and 5.02 points on cut answers for its two seeds. The editors were Claude Opus 5.5 and GPT-6 Astra.
Of 8 editing runs (4 per editor: 2 on Base, 2 on SFT seed 1), 7 submitted no edit. The one edit, by Opus 5.5 on SFT,
changed the combined score by −0.13 points [−0.57, +0.28], indistinguishable from a random edit of the same size and
footprint (+0.11 [−0.18, +0.41]). A separate Opus 5.5 run on the post-trained Qwen3.5-0.8B, in the setup of earlier
work (XLRA/weight-space-coding, leaks included), produced an edit worth +3.83 points under that work's grader and
+0.02 under ours. Intervals are 95% paired bootstrap intervals.

**Paper:** *Nothing Left to Fix: Weight-Space Programming on a Base Code Model*, Mandar Parikh, Independent
Researcher. (arXiv link to be added)

## Arms

| Arm | Weights | Decoding |
|---|---|---|
| 1 Base | Qwen3.5-0.8B-Base | plain sampling |
| 2 Decoding fixes | Base | presence penalty 1.5, Codex stop sequences |
| 3 SFT | Base after a full fine-tune (seeds 1 and 2) | plain sampling |
| 4 WSP on Base | Base edited by the editor | plain sampling |
| 5 WSP on SFT | SFT seed 1 edited by the editor | plain sampling |

Every design choice, with the options considered, is in [DESIGN.md](DESIGN.md). The comparison rules were fixed
before any results: [docs/preregistration.md](docs/preregistration.md).

## Repository layout

```
DESIGN.md                    every design choice and the options considered
docs/
  preregistration.md         pre-registered pass bars and comparison rules, with dates
  editor_differences.md      how the GPT-6 Astra runs differ from the Opus 5.5 runs
configs/                     all run settings (YAML)
  eval.yaml                  grading, arms 1-2 decoding, paired bootstrap
  sft.yaml                   SFT data and training (arm 3)
  practice.yaml              WSP practice set (APPS call-based problems)
  wsp.yaml, wsp_sft.yaml     WSP runs with Opus 5.5 (arms 4 and 5); wsp_smoke.yaml: harness smoke test
  wsp_codex.yaml, wsp_codex_sft.yaml   WSP runs with GPT-6 Astra (arms 4 and 5)
  wsp_xlra.yaml, xlra_eval.yaml        XLRA-setup comparison (run settings and XLRA's grading settings)
  lcb.yaml                   contamination check (dropped: no qualifying problems exist; nothing was run on GPU)
src/                         Modal entry points
  modal_app.py               shared image and volumes; environment check; model downloads
  eval.py                    sampling with vLLM, grading with EvalPlus (raw and cut), paired bootstrap
  measure_canonical.py       longest canonical solution in Qwen tokens (max-new-tokens check)
  sft_data.py, sft.py        SFT data build and training
  practice.py                WSP practice set build
  wsp_modal.py               Modal image and Sandbox for a WSP run
  wsp_merge.py               WSP edit -> edited / random-control / revert checkpoints + weight-change numbers
  sft_delta.py               SFT weight change and the seed-1 vs seed-2 yardstick
  xlra_practice.py           rebuilds XLRA's practice set for the XLRA-setup run
  jobs.py                    heartbeat / DONE / ERROR markers on the volume
harness/                     part of the weight-editing harness (see below)
  ATTRIBUTION.md             what was adapted from XLRA/weight-space-coding and every change made to it
  box.py                     the driver's client for one run's Modal Sandbox
  cli_backends.py            Codex CLI backend (GPT-6 Astra), with spend ledger and kill switch
  sandbox_start.sh           starts the GPU server and the editor's kernel inside the Sandbox
scripts/
  monitor.py, monitor_wsp.py watch Modal jobs and local WSP drivers via their markers
results/
  compare_table.md           paired bootstrap for every main comparison, per benchmark, cut and raw
  api_editors.md             all 8 editing runs (Opus 5.5 and GPT-6 Astra) and the GPT-6 Astra candidates
  xlra_addon.md              XLRA-setup comparison
requirements.txt             pinned versions (vLLM 0.34.0, torch 2.14.0, transformers 5.22.2, EvalPlus 0.3.1, ...)
```

## Running

Everything runs on [Modal](https://modal.com) (H100 GPUs for sampling and training; CPU otherwise). You need a Modal
account, the Modal client (`pip install modal==1.6.3`), and two Modal secrets: `huggingface` (used by most functions)
and `wandb` (SFT logging). The Modal image is built from `requirements.txt`. Modal app and volume names use the
project's working name, `code-wsp`:

- `code-wsp-vol`, mounted at `/vol`: all outputs (created if missing);
- `ncm-vol`, mounted read-only at `/ncm`: the SFT source pairs, from an earlier project
  (NCM), in `/ncm/data/code_v2` (see `configs/sft.yaml`). They are not included in this repository.

Run settings are in `configs/`; each job writes heartbeat, DONE and ERROR markers under `/vol/runs/` and its
results under `/vol/results/`.

### Setup

```
modal run src/modal_app.py::check            # package versions, tokenizer, both volumes (CPU)
modal run src/modal_app.py::download_base    # Qwen3.5-0.8B-Base snapshot into the volume
```

### Grading: arms 1 and 2 (configs/eval.yaml)

```
modal run src/eval.py::sanity                                     # canonical solutions through the grader
modal run src/eval.py::arm --name base --model base --decoding base
modal run src/eval.py::arm --name fixes --model base --decoding fixes
modal run src/eval.py::compare --a base --b fixes                 # paired bootstrap, every view
modal run src/measure_canonical.py::main                          # check behind the 1024-token cap
```

`arm` samples every problem with vLLM, writes raw and cut answers, and grades both with EvalPlus. Any checkpoint
folder on the volume can be passed as `--model` (arms 3 and 5 use `--decoding base`).

### SFT: arm 3 (configs/sft.yaml)

```
modal run src/sft_data.py::main                  # GPT-2 token rows -> text -> Qwen tokens (needs the source pairs)
modal run src/sft.py::smoke                      # short run: memory, speed, checkpoint and resume
modal run --detach src/sft.py::train --seed 1    # and --seed 2
modal run src/eval.py::arm --name sft_s1 --model /vol/sft/seed1/final --decoding base
modal run src/eval.py::compare --a base --b sft_s1
```

### WSP runs: arms 4 and 5

The run settings are in `configs/wsp.yaml` and `configs/wsp_sft.yaml` (Opus 5.5 via `claude -p`) and
`configs/wsp_codex.yaml` and `configs/wsp_codex_sft.yaml` (GPT-6 Astra via `codex exec`). The practice set is built by
`src/practice.py` (`modal run src/practice.py::main`, settings in `configs/practice.yaml`), and each run's Sandbox
image by `src/wsp_modal.py` (`modal run src/wsp_modal.py::check` checks the library APIs the harness relies on). The
driver of the editing runs is part of the harness that is not included (next section), and `src/practice.py`
also imports the harness's grader, so neither the practice set nor the editing runs can be rebuilt from this
repository alone. The differences between the two editors' runs are listed in
[docs/editor_differences.md](docs/editor_differences.md).

### Weight-change analysis (DESIGN.md #17)

```
modal run src/wsp_merge.py::main --run wsp-sft-2 --start /vol/sft/seed1/final
modal run src/sft_delta.py::main
```

`wsp_merge.py` reads a submitted edit from `/vol/wsp_submissions/<run>/` (edited tensors as fp32 `.npy` plus
`manifest.json`) and writes three checkpoints to `/vol/wsp_merged/<run>/`: `edited`, `random` (a random change on the
same entries with the same norm) and `revert` (the edited entries set back to Base), plus the weight-change numbers
in `/vol/results/<run>_weights.json`. Each checkpoint is graded with `src/eval.py::arm` like any other model.
`sft_delta.py` compares the two SFT seeds' weight changes, overall and on the edit's footprint. Both need the
submitted edit of run `wsp-sft-2`, which is not included in this repository.

### XLRA-setup comparison (results/xlra_addon.md)

```
modal run src/modal_app.py::download_post        # Qwen/Qwen3.5-0.8B at XLRA's revision; checks the weights hash
modal run src/eval.py::arm --name post --model /vol/models/qwen3.5-0.8b-post \
    --tokenizer /vol/models/qwen3.5-0.8b-post --decoding base                  # our grader (option 2b)
```

Grading under XLRA's own settings (options 2a and 2c, and the option-3 grading) was done by `src/xlra_eval.py`, which
runs XLRA's `harness/grade.py` and `harness/grade_run.py` unchanged and re-implements a few lines of XLRA's
`eval/evaluate.py` and `eval/eval_gen.py` (commit abeccb2). It is not included; the same grading can be rerun from
XLRA's public repository with the settings in `configs/xlra_eval.yaml`. The option-3 editing run (`configs/wsp_xlra.yaml`) used a copy of XLRA's pilot-10 harness, which is not
included either; `src/xlra_practice.py` rebuilds its practice set with that harness's `prep_practice.py` and reads
XLRA's `baseline/problems.jsonl` from a local clone at `~/xlra/weight-space-coding`.

### Monitoring

```
python3 scripts/monitor.py RUN:APP_ID[:hb] ...             # Modal jobs, via their markers on the volume
python3 scripts/monitor_wsp.py RUN:TMUX_SESSION ...        # local WSP drivers in tmux (macOS)
```

## Weight-editing harness (not included)

Our editing harness is adapted from [XLRA/weight-space-coding](https://github.com/XLRA/weight-space-coding)
(commits [abeccb2](https://github.com/XLRA/weight-space-coding/tree/abeccb2e0266219e6915a43ae9f4b580a6661993) and,
for the XLRA-setup run, [a27fd4b](https://github.com/XLRA/weight-space-coding/tree/a27fd4b094d5aaeb1509b1e64db978ee5d3a1c9b)),
which has no licence, so its code is not included here. [harness/ATTRIBUTION.md](harness/ATTRIBUTION.md) documents
every change we made to it. The harness will be added if its author grants permission.

Without it, the weight-editing runs can't be rerun from this repository. SFT, evaluation and grading, the
weight-change analysis and the XLRA-settings comparison (given XLRA's public repository) can, with these inputs from
outside this repository:

- SFT: the docstring-to-body source pairs on `ncm-vol`;
- weight-change analysis: the submitted edit of run `wsp-sft-2`;
- XLRA-settings comparison: XLRA's public evaluation code, as described above.

## Licence

MIT, see [LICENSE](LICENSE). The licence covers this repository's own code only.

## Citation

```bibtex
@misc{parikh2026nothinglefttofix,
  title  = {Nothing Left to Fix: Weight-Space Programming on a Base Code Model},
  author = {Mandar Parikh},
  year   = {2026},
  note   = {arXiv preprint, link to be added}
}
```
