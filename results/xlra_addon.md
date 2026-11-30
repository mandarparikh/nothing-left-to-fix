# XLRA add-on: why did XLRA get +13 points?

Subject: Qwen/Qwen3.5-0.8B (post-trained) @ 2fc0636, weights sha256 identical to XLRA's.
XLRA's final edit is not published, so it could not be graded. Pass@1 on the plus tests, %.
Intervals: 95% bootstrap over problems (10,000 resamples). Paired differences use the comparison rule fixed in advance (docs/comparison_rules.md).

## Option 2: the unedited post-trained model

| Checkpoint | Grader / settings | View | HumanEval+ | MBPP+ | Combined | Hit token limit |
|---|---|---|---|---|---|---|
| XLRA's report: original | XLRA (T 0.6 ×4, presence 1.5, 32k, chat + thinking) | | 25.8 | 16.1 | 19.0 (19.1) | 18.8% |
| XLRA's report: final edit E (pilot-14) | same | | 26.4 | 34.9 | 32.3 | 1.8% |
| Post-trained (2a) | XLRA, our run | | 24.85 [19.82, 29.88] | 16.40 [14.02, 18.98] | **18.96** [16.70, 21.31] | 18.4% |
| Post-trained + 4k thinking cap (2c) | XLRA | | 28.66 | 24.67 | 25.88 | 6.2% (21% force-closed) |
| Post-trained + 8k thinking cap (2c) | XLRA | | 29.27 | 23.48 | 25.23 | 5.4% (18% force-closed) |
| Post-trained (2b) | ours (plain prompt, T 0.2 ×10, 1024) | cut | 19.02 | 25.90 | 23.82 | 95% / 88% (HE / MBPP) |
| | | raw | 3.72 | 7.51 | 6.37 | |
| Post-trained + free fix (2b) | ours + presence 1.5 + Codex stops | cut | 18.66 | 25.95 | 23.75 | 1.1% / 0.5% |
| | | raw | 18.60 | 25.66 | 23.52 | |
| Base (arm 1, for reference) | ours | cut | 18.17 | 30.05 | 26.46 | 41% / 73% |

Paired differences (points, 95% CI):

| Comparison | HumanEval+ | MBPP+ | Combined |
|---|---|---|---|
| XLRA's edit E − original (XLRA's report, ± SE) | +0.61 ± 1.74 | +18.78 ± 1.56 | +13.28 ± 1.26 |
| 4k cap − no cap (XLRA settings) | +3.81 [+0.30, +7.47] real | +8.27 [+5.89, +10.78] real | +6.92 [+4.94, +8.90] real |
| 8k cap − no cap (XLRA settings) | +4.42 [+1.22, +7.62] real | +7.08 [+4.63, +9.59] real | +6.27 [+4.29, +8.30] real |
| Free fix − none, our grader, cut | −0.37 [−3.17, +2.26] | +0.05 [−1.27, +1.32] | −0.07 [−1.35, +1.14] |
| Free fix − none, our grader, raw | +14.88 [+10.37, +19.82] real | +18.15 [+15.08, +21.32] real | +17.16 [+14.58, +19.85] real |

Wrong function name ("wrong_interface", XLRA grader) out of 1,512 MBPP+ / 656 HumanEval+ answers:
original 636 / 11; 4k cap 527 / 0; 8k cap 516 / 3; XLRA's edit E 200 (MBPP+ and HumanEval+ together; XLRA original 622).

Caveats: 3 of 542 reference solutions fail under XLRA's grader on Modal (mbpp+/255 needs >2 GB, mbpp+/599 takes ~30 s
vs a 30 s limit, humaneval+/32's test is broken in the EvalPlus parquet at the pinned revision); this affects every
checkpoint alike. vLLM 0.34.0 here vs 0.32.0 for XLRA; H100 vs RTX 5090. Presence penalty in the cap runs' answer phase
counts only answer tokens.

## Option 3: one WSP run in XLRA's setup (XLRA setup, leaks included)

**All results in this section: XLRA setup, leaks included. They are kept out of the main tables.**

Run `wsp-xlra-1`: pilot-10 harness (XLRA commit a27fd4b), XLRA's practice set (rebuilt with their script), panel, example
prompt and briefs; claude-opus-5-5, effort max, 20 passes, 208 turns, 530k output tokens. Finished cleanly 2026-11-27 22:11.

**The edit:** one tensor, `layers.22.mlp.down_proj.weight`, column 2835 (the output of MLP neuron 2835) × 7. 1,024 weights,
rank 1, 9.0% relative change on that tensor. The editor's story: answers that open with a prose preamble often add a
trailing python block of asserts/prints after the solution; XLRA's extractor takes the **last** block, so no function is
defined ("wrong_interface"). The neuron fires at the solution's closing fence and pushes end-of-turn; ×7 makes the model
stop after the solution. Its own held-out check: +3.2 (SE 1.0). It reported that it could not fix the thinking loops.

| Checkpoint | Grader | View | HumanEval+ | MBPP+ | Combined |
|---|---|---|---|---|---|
| Post-trained (original) | XLRA | | 24.85 | 16.40 | 18.96 |
| WSP edit | XLRA | | 26.52 | 21.16 | **22.79** |
| Random edit, same entries and norm | XLRA | | 25.30 | 16.47 | 19.14 |
| Post-trained (original) | ours | cut | 19.02 | 25.90 | 23.82 |
| | | raw | 3.72 | 7.51 | 6.37 |
| WSP edit | ours | cut | 19.39 | 25.77 | 23.84 |
| | | raw | 3.66 | 6.98 | 5.98 |
| Random edit | ours | cut | 19.15 | 25.37 | 23.49 |
| | | raw | 4.21 | 7.65 | 6.61 |

Paired differences (points, 95% CI, comparison rule fixed in advance):

| Comparison | Grader | HumanEval+ | MBPP+ | Combined |
|---|---|---|---|---|
| Edit − original | XLRA | +1.68 [−1.68, +5.03] | +4.76 [+2.38, +7.21] real | +3.83 [+1.80, +5.81] real |
| Random − original | XLRA | +0.46 [−2.74, +3.66] | +0.07 [−1.98, +2.12] | +0.18 [−1.57, +1.89] |
| Edit − random | XLRA | +1.22 [−2.29, +4.73] | +4.70 [+2.25, +7.14] real | +3.64 [+1.61, +5.67] real |
| Edit − original | ours, cut | +0.37 [−0.30, +1.10] | −0.13 [−0.66, +0.37] | +0.02 [−0.41, +0.44] |
| Edit − original | ours, raw | −0.06 [−0.79, +0.73] | −0.53 [−1.24, +0.19] | −0.39 [−0.94, +0.17] |
| Random − original | ours, cut | +0.12 [−0.61, +0.85] | −0.53 [−1.06, −0.00] real (edge) | −0.33 [−0.76, +0.09] |
| Random − original | ours, raw | +0.49 [−0.24, +1.28] | +0.13 [−0.42, +0.69] | +0.24 [−0.20, +0.70] |
| Edit − random | ours, cut | +0.24 [−0.61, +1.04] | +0.40 [−0.19, +0.98] | +0.35 [−0.13, +0.83] |
| Edit − random | ours, raw | −0.55 [−1.59, +0.43] | −0.66 [−1.51, +0.16] | −0.63 [−1.27, +0.02] |

Wrong function name (XLRA grader), MBPP+ answers of 1,512: original 636, WSP edit 407, random 523.

**Reading.** Under XLRA's grader the edit is a real gain (+3.8, almost all MBPP+) and beats a random edit of the same
size. Under our grader the same edit does nothing (cut +0.02, raw −0.39). The edit fixes how answers interact with
XLRA's last-code-block extraction, which our grader does not use. So in this run the gain is a grading effect, found on
MBPP-style practice problems (the leak shaped *where* it looked, not the model's skill). It is +3.8, not XLRA's +13.3;
about +6.9 of XLRA's gap is available from a thinking cap alone (option 2). One run only.
