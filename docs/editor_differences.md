# API-editor add-on: differences from the Opus 5.5 runs

Everything not listed is identical: the driver, the editor prompt, the system prompt text, the Modal sandbox and GPU
server, the practice set, 20 passes, the 400k-token max_context handoff, the turn and code-run limits, and the starting
model. The Opus 5.5 runs used Claude Code (`claude -p`); the GPT-6 Astra runs used Codex CLI 0.172.0 (`codex exec`).
Configs: `configs/wsp.yaml` and `configs/wsp_sft.yaml` (Opus 5.5), `configs/wsp_codex.yaml` and
`configs/wsp_codex_sft.yaml` (GPT-6 Astra). Each pair differs only in `model` and `model_desc`.

| Item | Opus 5.5 (`claude -p`) | GPT-6 Astra (`codex exec`) |
|---|---|---|
| Billing | Max plan (API-price equivalent logged, not billed) | API key, billed; list prices in config |
| Reasoning setting | `--effort max` | `model_reasoning_effort = max`. The highest setting, `ultra`, adds automatic task delegation (a tool), so `max` is the highest without tools |
| System prompt | `--system-prompt` (replaces) | `model_instructions_file` (replaces Codex base instructions; sent as a developer message) |
| Tools | `--tools ""`: none | none act. Features off, model catalog override (tool_mode default, shell disabled, no patch/search/experimental tools), `[agents] enabled=false`. Codex still lists `request_user_input`, whose own description says Plan mode only and which exec mode rejects; any tool attempt is counted and logged |
| Extra context the CLI adds | none seen (safe mode; no project instruction file in the empty folder) | none: environment, permissions, collaboration, skills, apps instructions off; Codex's project instruction file is not read (project_doc_max_bytes 0) |
| Context window / compaction | 1M; driver handoff at 400k | default 272k raised to the model's 872k max so the same 400k handoff applies; Codex auto-compaction at 860k (never first). Requests over 272k input are billed at the long-context rate |
| Sampling | provider defaults | provider defaults (none set by Codex) |
| Sandbox for the CLI's own actions | not applicable (no tools) | `sandbox_mode read-only`, approvals never (no tools to use them) |
| Usage-limit waits | subscription limit: wait for reset | none (API); rate limits retried with backoff; billing/quota errors stop the run |
| Kill switch | none (subscription) | shared spend ledger (`~/wsp-runs/api_spend.json`); every API run stops when the total reaches $350 |
| Transcript | Claude Code conversation JSONL, with thinking | Codex rollout JSONL (reasoning summary only, if any) |
| Failed CLI call | Claude Code retries up to 8 times with backoff | retried once after 60 s, then the run stops |
| Usage report | per call | `codex exec --json` reports the thread's running totals; the driver takes per-turn differences (fixed after the smoke test) |
