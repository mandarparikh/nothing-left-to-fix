"""Watch Modal jobs via their markers on code-wsp-vol; exit as soon as something needs attention.

    python3 scripts/monitor.py RUN:APP_ID[:hb] ...      e.g. eval_base:ap-xxx sft_seed1:ap-yyy:hb

Every 5 min, per job: DONE -> finished; ERROR -> alert; app stopped without DONE -> alert;
`:hb` jobs also alert if heartbeat.json is older than 20 min while the app runs.
Exit 0 when all finished, 1 on any alert (printing which). Reads the volume, never a local log.
"""

import json
import subprocess
import sys
import tempfile
import time

VOL, EVERY, STALE = "code-wsp-vol", 300, 20 * 60


def ls(run):
    r = subprocess.run(["modal", "volume", "ls", VOL, f"runs/{run}"], capture_output=True, text=True)
    return {line.strip().split("/")[-1] for line in r.stdout.splitlines() if line.strip()}


def get(run, name):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["modal", "volume", "get", VOL, f"runs/{run}/{name}", d, "--force"], capture_output=True)
        try:
            return open(f"{d}/{name}").read()
        except FileNotFoundError:
            return None


def apps():
    out = subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True).stdout
    return {a["app_id"]: a for a in json.loads(out or "[]")}


def main(specs):
    jobs = [dict(zip(("run", "app", "hb"), s.split(":") + [""])) for s in specs]
    pending = {j["run"]: j for j in jobs}
    while pending:
        state = apps()
        for run, j in list(pending.items()):
            files = ls(run)
            if "DONE" in files:
                print(f"{time.strftime('%H:%M')} DONE {run}", flush=True)
                del pending[run]
                continue
            if "ERROR" in files:
                print(f"ALERT {run}: ERROR\n{(get(run, 'ERROR') or '')[-3000:]}", flush=True)
                sys.exit(1)
            a = state.get(j["app"])
            if a is None or a.get("stopped_at"):
                print(f"ALERT {run}: app {j['app']} stopped without DONE (state {a and a.get('state')})", flush=True)
                sys.exit(1)
            if j["hb"] and "heartbeat.json" in files:
                hb = json.loads(get(run, "heartbeat.json") or "{}")
                age = time.time() - hb.get("time", 0)
                if age > STALE:
                    print(f"ALERT {run}: heartbeat {age / 60:.0f} min old (last {hb})", flush=True)
                    sys.exit(1)
        if pending:
            time.sleep(EVERY)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
