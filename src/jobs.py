"""Shared job bookkeeping on code-wsp-vol, so a monitor can tell a live job from a dead one.

Every job has a folder /vol/runs/<name>/ holding:
    heartbeat.json  rewritten at most every `every` seconds: {"time", "step", ...metrics}
    DONE            written once, at the very end, with a short JSON summary
    ERROR           written if the job raises, with the traceback
Monitors read these with `modal volume ls/get code-wsp-vol runs/<name>`, never a local log.
"""

import json
import time
import traceback
from pathlib import Path

RUNS = Path("/vol/runs")


class Job:
    def __init__(self, name: str, volume, every: float = 180.0):
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.volume = volume
        self.every = every
        self._last = 0.0

    def beat(self, step, force: bool = False, **metrics):
        now = time.time()
        if not force and now - self._last < self.every:
            return
        self._last = now
        (self.dir / "heartbeat.json").write_text(json.dumps({"time": now, "step": step, **metrics}))
        self.volume.commit()

    def done(self, **summary):
        (self.dir / "DONE").write_text(json.dumps({"time": time.time(), **summary}, indent=1))
        self.volume.commit()

    def error(self):
        (self.dir / "ERROR").write_text(traceback.format_exc())
        self.volume.commit()

    def is_done(self) -> bool:
        return (self.dir / "DONE").exists()
