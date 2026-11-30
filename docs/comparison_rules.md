# Pass bars and comparison rules, fixed in advance

Each set of rules below was fixed on the date given, before any of the results it applies to existed.

Arms: 1 = Base (Qwen3.5-0.8B-Base, released weights); 2 = decoding fixes (Base weights, presence penalty 1.5 and
the Codex stop sequences); 3 = SFT; 4 = WSP on Base; 5 = WSP on SFT seed 1. Design details: `DESIGN.md`.

## Main study (fixed 2026-11-27, before any results)

A difference between two arms is real only if its 95% paired bootstrap interval (10,000 resamples of the 542
problems) excludes 0 (`DESIGN.md` #10). Headline is the combined score on the cut view, with raw reported beside it.
Planned comparisons: 4 vs 1, 4 vs 2, 4 vs 3, 3 vs 1, 5 vs 3. Each WSP run and each SFT seed is reported separately
(no averaging).

## XLRA-setup comparison (fixed 2026-11-27, before any of its results)

Option 2 grades the unedited post-trained model; option 3 is one WSP run in XLRA's own pilot-10 setup, leaks included
(`results/xlra_addon.md`).

Same paired bootstrap rule as above, reported for HumanEval+, MBPP+ and combined. Planned comparisons, all against the
unedited post-trained model (Qwen/Qwen3.5-0.8B, XLRA's revision `2fc0636`) unless stated:

- (a) XLRA settings: our score is reported with its 95% interval beside XLRA's 19.0% (HumanEval+ 25.8, MBPP+ 16.1);
  no reproduction pass bar was set.
- (b) Our grader, free fix − none, cut and raw.
- (c) XLRA settings, 4k cap − no cap and 8k cap − no cap.
- (d) Option 3: WSP edit − original, random control − original, WSP edit − random, under XLRA settings and under our
  grader (cut and raw).

Every option-3 result is labelled "XLRA setup, leaks included" and stays out of the main tables.

## API-editor add-on: GPT-6 Astra on Base (fixed 2026-11-27, before any of its runs)

Same rule. Each run is reported separately. If a run submits an edit: edit − Base, random edit (same footprint and
norm) − Base, edit − random; our grader, cut and raw, HumanEval+, MBPP+ and combined. A run that submits no edit is
reported as "no edit" (identical to Base, as arm 4).

## API-editor add-on: GPT-6 Astra on SFT seed 1 (fixed 2026-11-28, before those runs)

Same rule. A submitted edit is graded together with a random edit of the same footprint and norm, with the arm-5
comparisons. A run that submits no edit is reported as "no edit" (identical to SFT seed 1).
