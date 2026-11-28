"""Headless Codex CLI and Gemini CLI backends for the driver (second-editor add-on, docs/editor_differences.md).

Each mirrors ClaudeCodeBackend: the CLI runs as the local user in the empty folder ~/wsp-runs/<run>/agent with a
minimal environment, its own system prompt replaced by the driver's SYSTEM text, and every built-in tool turned off,
so the editor can act only through the blocks in its replies. The CLI saves the conversation on disk and resumes it by
id, so only the newest message is sent; the CLI's transcript is copied to messages/.

API keys: the driver is launched with ~/.code-wsp-keys sourced. API_KEYS() takes the keys out of the driver's own
environment at import, so nothing else the driver starts (Modal client, sandboxes) sees them; each CLI call gets
only its own key. Keys are never written to the run folder or logged.

Spend: every call is priced from the run config's `prices` and added to ~/wsp-runs/api_spend.json (one ledger for
all API runs). Before each call the total is checked against `kill_usd` (the kill switch); past it the run stops.
"""
import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import time
import uuid

_KEYS = {k: os.environ.pop(k) for k in ("OPENAI_API_KEY", "GEMINI_API_KEY") if k in os.environ}
LEDGER = os.path.expanduser("~/wsp-runs/api_spend.json")
SYSTEM_TEXT = None  # set by the driver (ClaudeCodeBackend.SYSTEM) so all three editors get the same system prompt


class KillSwitch(Exception):
    """Total API spend reached kill_usd."""


class BillingError(Exception):
    """The provider refused for billing / quota reasons (a real blocker: stop, do not retry)."""


def ledger_add(run, usd):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    with open(LEDGER + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}
        d[run] = round(d.get(run, 0.0) + usd, 6)
        tmp = LEDGER + ".tmp"
        json.dump(d, open(tmp, "w"), indent=1)
        os.replace(tmp, LEDGER)
        return sum(d.values())


def ledger_total():
    return sum(json.load(open(LEDGER)).values()) if os.path.exists(LEDGER) else 0.0


def scrub(text):
    """Remove any key text from a string before it is logged (defence in depth)."""
    for v in _KEYS.values():
        if v:
            text = text.replace(v, "<key>")
    return re.sub(r"(sk-[A-Za-z0-9_-]{6})[A-Za-z0-9_-]+|(AIza[A-Za-z0-9_-]{4})[A-Za-z0-9_-]+", "<key>", text)


RATE = re.compile(r"\b429\b|rate.?limit|too many requests|overloaded|\b5\d\d\b|unavailable|timed? ?out|"
                  r"connection (?:reset|refused|error)|fetch failed|stream disconnected", re.I)
BILLING = re.compile(r"insufficient_quota|billing|\b402\b|payment required|prepayment credits|exceeded your current quota|quota exceeded|payment|"
                     r"credit balance|spending limit|RESOURCE_EXHAUSTED.*(?:quota|billing)", re.I)
EMPTY = re.compile(r"INVALID_STREAM|no final response text", re.I)
AUTH = re.compile(r"\b401\b|\b403\b|invalid api key|incorrect api key|api key not valid|unauthori[sz]ed|"
                  r"permission denied", re.I)


class _CliBackend:
    name = "cli"

    def __init__(self, cfg, log, run_dir, run_name):
        self.cfg, self.log, self.run_dir, self.run_name = cfg, log, run_dir, run_name
        self.cwd = os.path.join(run_dir, "agent")
        os.makedirs(self.cwd, exist_ok=True)
        os.makedirs(f"{run_dir}/messages", exist_ok=True)
        self.session = None
        self.prices = cfg["prices"]
        self.kill_usd = float(cfg["kill_usd"])
        self.tool_attempts = 0
        self.empty_replies = 0
        if not _KEYS.get(self.key_name):
            raise SystemExit(f"{self.key_name} is not set: launch the driver with ~/.code-wsp-keys sourced")
        self.setup()

    def env(self, extra):
        node_dir = os.path.dirname(shutil.which(self.cfg["cli_bin"]) or self.cfg["cli_bin"])
        e = {"HOME": os.path.expanduser("~"), "USER": os.environ.get("USER", ""),
             "PATH": f"{node_dir}:/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb"}
        e.update(extra)
        return e

    def new_session(self):
        self.session = None

    def check_kill(self):
        total = ledger_total()
        if total >= self.kill_usd:
            raise KillSwitch(f"API spend ${total:.2f} reached the kill switch (${self.kill_usd:.0f})")

    def respond(self, messages: list) -> dict:
        errors = 0
        while True:
            self.check_kill()
            try:
                res = self.call_once(messages[-1]["content"])
            except subprocess.TimeoutExpired:
                res = {"error": "no reply within 4 hours"}
            if res.get("usage_usd"):
                total = ledger_add(self.run_name, res["usage_usd"])
                res["ledger_total"] = total
            if not res.get("error"):
                break
            blob = scrub(str(res["error"]))[:600]
            empty = bool(EMPTY.search(blob))
            if BILLING.search(blob):
                raise BillingError(f"{self.name}: {blob}")
            if AUTH.search(blob) and not RATE.search(blob):
                raise SystemExit(f"{self.name} sign-in problem: {blob}")
            errors += 1
            if errors >= 2:  # retry once, no more
                if empty:  # thoughts but no reply text = an empty reply (as an empty claude -p reply is handled)
                    self.log(f"{self.name}: no reply text twice (thoughts only); passed on as an empty reply")
                    self.empty_replies += 1
                    res = {"text": "", "tool_calls": 0, "context": 0, "usage_usd": 0.0, "usage": {}}
                    break
                raise RuntimeError(f"{self.name} failed twice: {blob}")
            self.log(f"{self.name} error ({blob[:300]}); retrying once in 60 s")
            time.sleep(60)
        self.copy_transcript()
        if res.get("tool_calls"):
            self.tool_attempts += res["tool_calls"]
            self.log(f"{self.name}: the model attempted {res['tool_calls']} tool call(s) this turn "
                     f"({self.tool_attempts} in this run); none can act")
        u = res["usage"]
        block = {"type": "text", "text": res["text"]}
        return dict(refusal=False, text=res["text"], thinking=res.get("thinking", ""), content=[block], raw=[block],
                    usage=u, stop_reason="success", model=self.cfg["agent_model"], context=res["context"],
                    usd=res.get("usage_usd", 0.0), ledger_total=res.get("ledger_total"),
                    tool_calls=res.get("tool_calls", 0))


class CodexBackend(_CliBackend):
    """codex exec (Codex CLI) with gpt-6-astra. Tools are removed three ways: features off in config.toml, a
    model catalog entry with tool_mode default / shell disabled / no patch, search or experimental tools, and
    [agents] off. Codex still lists request_user_input, which its own description limits to Plan mode and which
    exec mode rejects (docs/editor_differences.md)."""
    name = "codex"
    key_name = "OPENAI_API_KEY"

    def new_session(self):
        self.session, self.prev_total = None, {}

    def setup(self):
        self.prev_total = {}  # `codex exec --json` reports the thread's running totals; per turn = difference
        self.home = f"{self.run_dir}/codex_home"
        os.makedirs(self.home, exist_ok=True)
        open(f"{self.home}/system.md", "w").write(SYSTEM_TEXT)
        cat = json.loads(subprocess.run([self.cfg["cli_bin"], "debug", "models"], capture_output=True, text=True,
                                        env=self.env({"CODEX_HOME": self.home}), timeout=120).stdout)
        m = [x for x in cat["models"] if x["slug"] == self.cfg["agent_model"]]
        if not m:
            raise SystemExit(f"{self.cfg['agent_model']} is not in the Codex model catalog")
        m = m[0]
        for k in ("apply_patch_tool_type", "web_search_tool_type"):
            m.pop(k, None)
        m.update(self.cfg["cli"]["catalog_overrides"])
        json.dump({"models": [m]}, open(f"{self.home}/catalog.json", "w"))
        c = self.cfg["cli"]
        lines = [f'model = "{self.cfg["agent_model"]}"',
                 f'model_reasoning_effort = "{self.cfg["effort"]}"',
                 f'model_instructions_file = "{self.home}/system.md"',
                 f'model_catalog_json = "{self.home}/catalog.json"',
                 f'model_context_window = {int(c["model_context_window"])}',
                 f'model_auto_compact_token_limit = {int(c["model_auto_compact_token_limit"])}']
        lines += [f"{k} = {json.dumps(v)}" for k, v in c["top"].items()]
        for section, kv in c["sections"].items():
            lines.append(f"\n[{section}]")
            lines += [f"{k} = {json.dumps(v)}" for k, v in kv.items()]
        open(f"{self.home}/config.toml", "w").write("\n".join(lines) + "\n")
        v = subprocess.run([self.cfg["cli_bin"], "--version"], capture_output=True, text=True, timeout=60).stdout
        self.log(f"Codex CLI {v.strip()} set up in {self.home} (tools off, effort {self.cfg['effort']})")

    def call_once(self, text):
        args = [self.cfg["cli_bin"], "exec"]
        if self.session:
            args += ["resume", "--json", "--skip-git-repo-check", self.session, "-"]
        else:
            args += ["--json", "--skip-git-repo-check", "-"]
        r = subprocess.run(args, input=text, capture_output=True, text=True, cwd=self.cwd, timeout=4 * 3600,
                           env=self.env({"CODEX_HOME": self.home, "CODEX_API_KEY": _KEYS[self.key_name]}))
        texts, thinking, tools, usage, err = [], [], 0, None, None
        for line in r.stdout.splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            t = e.get("type")
            if t == "thread.started":
                self.session = e["thread_id"]
            elif t == "item.completed":
                it = e.get("item", {})
                k = it.get("type")
                if k == "agent_message":
                    texts.append(it.get("text", ""))
                elif k == "reasoning":
                    thinking.append(it.get("text", ""))
                elif k == "error":
                    pass  # config notices (deprecations, code-mode host off); real failures come as turn.failed
                else:
                    tools += 1
            elif t == "turn.completed":
                usage = e.get("usage") or {}
            elif t in ("turn.failed", "error"):
                err = json.dumps(e.get("error") or e)
        if usage is None and err is None:
            err = f"no turn.completed (exit {r.returncode}): {r.stderr[-800:]}"
        out = {"text": "\n\n".join(texts), "thinking": "\n\n".join(thinking), "tool_calls": tools}
        if usage is not None:
            tot = {k: int(usage.get(k, 0)) for k in ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
                                                     "output_tokens", "reasoning_output_tokens")}
            d = {k: tot[k] - self.prev_total.get(k, 0) for k in tot}  # this turn only (one model request: no tools)
            self.prev_total = tot
            usage = d
            inp, cached = d["input_tokens"], d["cached_input_tokens"]
            write = d["cache_write_input_tokens"]
            outt = d["output_tokens"]
            p = self.prices["long" if inp > self.prices["long_above_input_tokens"] else "standard"]
            usd = ((inp - cached - write) * p["input"] + cached * p["cached_input"] + write * p["cache_write"]
                   + outt * p["output"]) / 1e6
            out.update(usage={"input_tokens": inp - cached - write, "cache_read_input_tokens": cached,
                              "cache_creation_input_tokens": write, "output_tokens": outt,
                              "reasoning_output_tokens": int(usage.get("reasoning_output_tokens", 0))},
                       context=inp, usage_usd=usd)
        if err and usage is None:
            out["error"] = err
        return out

    def copy_transcript(self):
        if self.session:
            for f in glob.glob(f"{self.home}/sessions/**/*{self.session}*.jsonl", recursive=True):
                shutil.copy(f, f"{self.run_dir}/messages/codex_{self.session}.jsonl")


class GeminiBackend(_CliBackend):
    """gemini -p (Gemini CLI) with gemini-4-neon. Tools off via tools.core/exclude, agents and skills off; system
    prompt replaced through GEMINI_SYSTEM_MD; thinking level from modelConfigs; compression above the driver's
    handoff point, loop detection and the next-speaker check off. The CLI still sends its session_context
    message (date, OS, the empty work folder). Not used for any reported run."""
    name = "gemini"
    key_name = "GEMINI_API_KEY"

    def setup(self):
        self.home = f"{self.run_dir}/gemini_home"
        os.makedirs(f"{self.home}/.gemini", exist_ok=True)
        open(f"{self.home}/system.md", "w").write(SYSTEM_TEXT)
        c = self.cfg["cli"]
        settings = json.loads(json.dumps(c["settings"]))
        settings.setdefault("modelConfigs", {})["customOverrides"] = [
            {"match": {"model": self.cfg["agent_model"]},
             "modelConfig": {"generateContentConfig": {"thinkingConfig": {"thinkingLevel": self.cfg["effort"],
                                                                          "includeThoughts": True}}}}]
        json.dump(settings, open(f"{self.home}/.gemini/settings.json", "w"), indent=1)
        v = subprocess.run([self.cfg["cli_bin"], "--version"], capture_output=True, text=True, timeout=60,
                           env=self.env({"HOME": self.home})).stdout
        self.log(f"Gemini CLI {v.strip()} set up in {self.home} (tools off, thinking {self.cfg['effort']})")

    def call_once(self, text):
        args = [self.cfg["cli_bin"], "-m", self.cfg["agent_model"], "--skip-trust", "--output-format", "json"]
        if self.session:
            args += ["--resume", self.session]
        else:
            self.session = f"{uuid.uuid4()}"
            self.fresh = True
            args += ["--session-id", self.session]
        args += ["-p", ""]
        r = subprocess.run(args, input=text, capture_output=True, text=True, cwd=self.cwd, timeout=4 * 3600,
                           env=self.env({"HOME": self.home, "GEMINI_API_KEY": _KEYS[self.key_name],
                                         "GEMINI_SYSTEM_MD": f"{self.home}/system.md"}))
        try:
            d = json.loads(r.stdout)
        except ValueError:
            m = r.stdout.rfind('{\n  "session_id"')
            try:
                d = json.loads(r.stdout[m:]) if m >= 0 else {}
            except ValueError:
                d = {}
        if not d or d.get("error"):
            if getattr(self, "fresh", False) and not glob.glob(f"{self.home}/.gemini/tmp/*/chats/*{self.session[:8]}*"):
                self.session = None  # nothing was saved under that id: start again next try
            return {"error": json.dumps(d.get("error")) if d.get("error") else f"exit {r.returncode}: {r.stderr[-800:]}"}
        self.fresh = False
        stats = (d.get("stats") or {}).get("models", {})
        prompt = cached = cand = thoughts = 0
        last_prompt = 0
        for mstats in stats.values():
            t = mstats.get("tokens", {})
            prompt += int(t.get("prompt", 0))
            cached += int(t.get("cached", 0))
            cand += int(t.get("candidates", 0))
            thoughts += int(t.get("thoughts", 0))
            last_prompt = max(last_prompt, int(t.get("prompt", 0)))
        reqs = sum(int(m.get("api", {}).get("totalRequests", 0)) for m in stats.values())
        tools = int(((d.get("stats") or {}).get("tools") or {}).get("totalCalls", 0))
        p = self.prices["standard"]
        usd = ((prompt - cached) * p["input"] + cached * p["cached_input"] + (cand + thoughts) * p["output"]) / 1e6
        if reqs > 1:
            self.log(f"gemini: {reqs} model requests in one turn (models: {list(stats)})")
        return {"text": d.get("response") or "", "tool_calls": tools, "context": last_prompt, "usage_usd": usd,
                "usage": {"input_tokens": prompt - cached, "cache_read_input_tokens": cached,
                          "cache_creation_input_tokens": 0, "output_tokens": cand + thoughts,
                          "reasoning_output_tokens": thoughts}}

    def copy_transcript(self):
        if self.session:
            for f in glob.glob(f"{self.home}/.gemini/tmp/*/chats/*{self.session[:8]}*"):
                shutil.copy(f, f"{self.run_dir}/messages/gemini_{os.path.basename(f)}")
