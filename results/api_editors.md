# API-editor add-on: WSP on Base and SFT seed 1 with GPT-6 Astra (Codex CLI)

Setup: same harness, brief, system prompt, work folder, 20 forward passes, APPS practice set and stopping rules as
the Opus 5.5 Base runs (arm 4). GPT-6 Astra (`gpt-6-astra`) via `codex exec`, reasoning effort `max`, tools off.
Differences from the Opus runs: docs/editor_differences.md.

| Run | Editor | Turns | Passes | Code runs | Output tokens (reasoning) | API cost | Edit submitted |
|---|---|---|---|---|---|---|---|
| wsp-base-1 | Opus 5.5 | 123 | 20 | 100 | 243,740 | Max plan ($11.13 equivalent) | no |
| wsp-base-2 | Opus 5.5 | 139 | 20 | 114 | 222,210 | Max plan ($10.39 equivalent) | no |
| wsp-codex-1 | GPT-6 Astra | 47 | 20 | 26 | 39,660 (19,968) | $4.54 | **no** |
| wsp-codex-2 | GPT-6 Astra | 47 | 20 | 26 | 36,950 (18,579) | $4.22 | **no** |

SFT seed 1 (arm 5; Codex config configs/wsp_codex_sft.yaml):

| Run | Editor | Turns | Passes | Code runs | Output tokens (reasoning) | API cost | Edit submitted |
|---|---|---|---|---|---|---|---|
| wsp-sft-1 | Opus 5.5 | 136 | 20 | 114 | 240,280 | Max plan ($11.28 equivalent) | no |
| wsp-sft-2 | Opus 5.5 | 148 | 20 | 126 | 263,829 | Max plan ($12.71 equivalent) | yes: 22.95 vs SFT 23.08 combined (cut = raw), −0.13 [−0.57, +0.28]; random edit +0.11 [−0.18, +0.41] |
| wsp-codex-sft-1 | GPT-6 Astra | 49 | 20 | 28 | 48,674 (28,314) | $5.33 | **no** |
| wsp-codex-sft-2 | GPT-6 Astra | 52 | 20 | 30 | 49,143 (27,611) | $5.80 | **no** |

No Codex run submitted an edit (Base or SFT), so each is identical to its starting checkpoint (no grading needed).

What the editors report (their claims, checked only through their own practice-set measurements):

| Run | Located | Best candidate | Held-out practice result | Why not kept |
|---|---|---|---|---|
| wsp-codex-1 | copy heads 11.1, 15.7, 19.5, 23.5 (same as both Opus editors) | conditional suppression of those heads' output gates, 1,048,576 `q_proj` weights | 7.36% → 7.12%, −0.23 points (SE 0.41), 1,278 problems; syntax errors −3.13, wrong answers +3.13 | no gain; failures changed type |
| wsp-codex-2 | repetition direction in head 15.7; head 23.5 | rank-one correction on 15.7, head 23.5 zeroed (520,613 weights) | 8.02% → 8.74%, +0.72 (SE 0.47), 1,534 problems; repetitive bodies 28.4% → 16.4% | below its own two-SE bar; repaired loops became wrong programs |
| wsp-codex-sft-1 | docstring-boundary stub decision (L15 MLP neuron 779); repetition neuron L12.1226 | subtract an instruction-contrast direction from `layers.15.mlp.down_proj` column 779 (1,024 weights) | +0.78 (SE 0.55), 512 problems, one-sided p 0.145; stubs 17 → 5; the L12 neuron ×32 cut loops 17 → 3 with correct answers 28 → 28 | failed its predeclared acceptance test |
| wsp-codex-sft-2 | copy head 15.7 | halve head 15.7's `o_proj` columns 1792:2048 (262,144 weights) | 7.43% → 7.30%, −0.13 (SE 0.31), 1,534 problems; NameErrors 171 → 193 | no gain; broke useful copying |

Spend (list prices, cli_backends ledger): Codex Base runs $8.76, Codex SFT runs $11.13, Codex smoke and stopped/aborted starts $9.85.
Each editor's final report (final_answer.md in its local run folder) is not included in this repository.
