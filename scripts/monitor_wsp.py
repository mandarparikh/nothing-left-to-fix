"""Watch local WSP drivers (tmux) plus their markers on code-wsp-vol; exit on the first event.

    python3 scripts/monitor_wsp.py wsp-base-1:wsp1 wsp-base-2:wsp2      RUN:TMUX_SESSION ...

Every 5 min, per run: DONE or ERROR on the volume; heartbeat status not running/waiting (e.g. a cap
stop, which writes no marker); tmux session gone; heartbeat older than 20 min (unless waiting out a
usage limit); driver log not growing for 45 min. Also alerts if the local machine's free memory (macOS
`memory_pressure`) is under 30%.
Exit 0 when every run is DONE, 1 on any alert.
"""

import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from monitor import get, ls  # noqa: E402

EVERY, STALE, LOG_STALE = 300, 20 * 60, 45 * 60  # one max-effort turn can think for a long time
LOGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")  # driver logs: <repo>/outputs


def alert(msg):
    print(f"{time.strftime('%H:%M')} ALERT {msg}", flush=True)
    sys.exit(1)


def main(specs):
    pending = dict(s.split(":") for s in specs)
    while pending:
        mem = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
        free = re.search(r"free percentage: (\d+)%", mem)
        if free and int(free.group(1)) < 30:
            alert(f"Mac free memory {free.group(1)}% (< 30%)")
        for run, session in list(pending.items()):
            vol = f"wsp-{run}"
            files = ls(vol)
            if "DONE" in files:
                print(f"{time.strftime('%H:%M')} DONE {run}", flush=True)
                del pending[run]
                continue
            if "ERROR" in files:
                alert(f"{run}: ERROR\n{(get(vol, 'ERROR') or '')[-3000:]}")
            hb = json.loads(get(vol, "heartbeat.json") or "{}")
            status = str(hb.get("status", ""))
            if status and not status.startswith(("running", "new", "wait")) and not hb.get("waiting_until"):
                alert(f"{run}: status {status!r} (heartbeat {hb})")
            alive = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
            if not alive:
                alert(f"{run}: tmux session {session} gone without DONE (last heartbeat {hb})")
            if hb and not hb.get("waiting_until") and time.time() - hb.get("time", 0) > STALE:
                alert(f"{run}: heartbeat {(time.time() - hb['time']) / 60:.0f} min old ({hb})")
            log = f"{LOGS}/{run}.log"
            if os.path.exists(log) and not hb.get("waiting_until") and time.time() - os.path.getmtime(log) > LOG_STALE:
                alert(f"{run}: driver log silent for {(time.time() - os.path.getmtime(log)) / 60:.0f} min")
        if pending:
            time.sleep(EVERY)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
