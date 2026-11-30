# Design choices

One place to look up every design decision, with the options that were considered (✅ marks the option taken).
All choices were fixed on 2026-11-27, before the runs they apply to. Later changes are marked as updates (#16, #18).

## Setup

**1. Subject: Qwen3.5-0.8B-Base**
- Base ✅: a clean model for SFT to be measured on; short outputs, so grading is cheap.
- Post-trained: directly comparable with XLRA, but Qwen's own fine-tuning muddies "what did SFT add?", and thinking makes outputs up to 32k tokens.

**2. Generation engine: vLLM for every arm**
- vLLM ✅: fast; one engine for all arms. Hugging Face generate: simpler, but much slower.

**3. Storage: outputs on `code-wsp-vol`; `ncm-vol` read-only for the source data**
- Keeps this project's files separate from the source data's volume (from an earlier project, NCM), with nothing copied.

## Grading (applies to every arm)

**4. Sampling: temperature 0.2, 10 samples per problem**
- T 0.2 × 10 ✅: the standard EvalPlus setting; sampling noise about ±0.6 points.
- Greedy (always the single most likely token, one sample): noise-free, but one tiny weight change can flip a problem.
- T 0.8 × 20: shows more loops, but scores are lower and harder to compare with others'.

**5. Max new tokens: 1024**
- The longest correct reference solution is 356 tokens, so hitting 1024 means the model is looping. 256 could cut off real answers; 2048 wastes compute.

**6. Cleanup: grade every answer twice, raw and cut at the end of the function**
- Both ✅: raw minus cut shows how much of a gain is just "learned to stop", for no extra generation cost.
- Cut only: standard practice, but it hides stopping gains. Raw only: penalises trailing junk that anyone using the model would strip.

**7. Headline view: cut; raw reported next to it**
- Cut is what other base-model papers report. Raw sits beside it, as the stopping check.

## Arm 2: decoding fixes

**8. Loop penalty: presence penalty 1.5**
- Presence 1.5 ✅: XLRA's value, so we don't tune it on our own test set. It may hurt code that legitimately repeats names; the comparison with arm 1 will show that.
- Repetition penalty 1.1: also penalises reusing names from the prompt. Tuning on held-out data: we have no tests there, so we'd tune on a proxy.

**9. Stop sequences: `\ndef `, `\nclass `, `\nif `, `\nprint(`, `\n#`**
- The standard Codex/HumanEval set ✅: easy to cite. A longer custom set needs justifying; using none leaves arm 2 with only the penalty.

## Comparison rule (fixed in advance)

**10. A difference is "real" only if its 95% paired bootstrap interval excludes 0**
- The interval comes from resampling the 542 problems 10,000 times, comparing two arms on the same problems (paired). We report HumanEval+, MBPP+ and the two combined; the headline is the combined score.
- Paired ✅: every arm sees the same problems, so pairing removes the "which problems" noise (about ±1.7 points).
- A fixed threshold such as "+3 points" is arbitrary. An unpaired test is too weak at this sample size.
- Planned comparisons: arm 4 vs 1, 4 vs 2, 4 vs 3, 3 vs 1, and 5 vs 3. No multiple-comparison correction; all intervals are shown.
- The full rules, including those for the two add-on comparisons, and the dates they were fixed are in `docs/comparison_rules.md`.

## Arm 3: SFT

**11. Data: 500k of our docstring→body pairs, 1 pass through them**
- The pairs are stored as GPT-2 tokens. We decode them back to text, check a sample is exact, then re-tokenize with Qwen's tokenizer.
- 500k ✅: about 100M tokens, roughly 1–2 GPU-hours. All 6.29M would take about 12 h, too slow for our timeline. Under 100k risks a weak SFT baseline.

**12. Method: full fine-tune, not LoRA**
- Full ✅: produces a full weight change to compare with WSP's. LoRA would force SFT's change into a narrow shape and bias the weight comparison.

**13. Settings: AdamW optimiser, learning rate 1e-5, cosine decay with 3% warm-up, batch 128, max length 1024, bf16, loss only on the function body, 2 seeds, each reported separately**
- These are standard small full-fine-tune values. A higher learning rate risks wrecking what the base model already knows. The prompt format matches the grading format.
- Before the full run, a short smoke test measures peak memory.

## Arm 4 (and 5): WSP

**14. Harness: port XLRA's to Modal**
- Same editing protocol (the editor replies with a code block, the driver runs it and sends back the result), same `claude -p` flags, Opus 5.5 on the Max plan. The GPU server moves to a Modal function.
- Their leaks get removed: the MBPP practice set, the MBPP panel, the example prompt and their briefs.

**15. Practice set: APPS call-based problems only (the ones that ask for a named function), with their tests; fall back to KodCode if too few**
- Decontaminate with the same 13-gram check against HumanEval/MBPP. Keep only problems with ≥3 tests. Result: **1,790 problems**; KodCode not needed.
- If fewer than **300** problems survive, add decontaminated KodCode function problems with tests to fill the gap.
- Call-based ✅: same format as the benchmarks (complete a function), has tests, and isn't a benchmark.
- All of APPS: most of it is stdin/stdout, a different format. Held-out pairs only: no tests.

**16. Runs: 20 forward passes per run; 2 WSP runs on Base, each reported separately (not averaged); arm 5 = 1 run on SFT seed 1, if time allows. At most 2 `claude -p` runs at once, and only if the local machine has ≥30% free memory**
- Update (after both Base runs made no edit): arm 5 = 2 runs on SFT seed 1.
- Every comparison involving arm 4 is reported for each run.

## Weight-change analysis

**17. Compare the WSP and SFT weight changes**
- Which tensors and layers each changes, and by how much relative to the weight's size.
- Cosine similarity of the two changes on the parameters WSP touched.
- Graded swaps:
  - (a) SFT's change applied only where WSP edited;
  - (b) SFT's change everywhere except there;
  - (c) a random edit of the same size and footprint as WSP's (control).
- **The SFT seed-1 vs seed-2 change is the yardstick**: if WSP's change looks as similar to SFT's as two SFT runs look to each other, it rediscovered SFT.
- All of it is arithmetic on saved weights plus cheap grading.

## Contamination check

**18. Contamination check: dropped** (update, 2026-11-27)
- Planned: LiveCodeBench problems released after Qwen3.5-0.8B-Base (2026-02-28). None exist: the newest official LiveCodeBench problems are from 2025-04-06 (`configs/lcb.yaml`).
- Instead, the paper says so in Limitations. Comparisons are paired on the same problems, so contamination would raise every arm alike.

## Estimated spend: about $150–300

Grading is about $1 per arm per view. SFT is about $20–40 (2 seeds). WSP GPU time is about $20–70 per run.
