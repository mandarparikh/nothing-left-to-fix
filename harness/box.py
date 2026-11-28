"""The driver's handle on one run's Modal Sandbox (code-wsp; replaces XLRA's Docker calls).

The Sandbox (src/wsp_modal.py) runs the GPU server and the editor's kernel. Everything the driver
did with `docker run/exec` and host paths goes through here: kernel calls, request and result
files, grading, and a local mirror of /work's small files (edits, notes), which is what survives
if the Sandbox dies and is restored into a new one.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import wsp_modal  # noqa: E402  (also imports modal_app)

MIRROR_MAX_BYTES = 200 << 20  # /work files up to this size are mirrored locally (not gen_* / fwd_* outputs)


class Box:
    def __init__(self, name, run_dir, cfg, log):
        self.name, self.run_dir, self.cfg, self.log = name, run_dir, cfg, log
        self.mirror = f"{run_dir}/work_mirror"
        os.makedirs(self.mirror, exist_ok=True)
        self.sb = None
        self.gpu_ready = False
        self.peak_gpu_mib = 0

    # --- lifecycle ---

    def attach(self):
        """Reuse a running Sandbox of this run (its kernel keeps its variables). True if one was found."""
        self.sb = wsp_modal.find_sandbox(self.sandbox_name)
        if self.sb is not None:
            self.log(f"attached to the running sandbox {self.sb.object_id}")
            self.gpu_ready = self.exists("/requests/server.ready")
        return self.sb is not None

    @property
    def sandbox_name(self):
        return f"wsp-{self.name}"

    def alive(self):
        return self.sb is not None and self.sb.poll() is None

    def create(self, practice_dir, start_dir):
        """A new Sandbox: upload the practice set, the start edit and the /work mirror, then start both servers."""
        t0 = time.time()
        self.sb = wsp_modal.create_sandbox(self.sandbox_name, model=self.cfg["model"], gpu=self.cfg["gpu"])
        self.log(f"sandbox {self.sb.object_id} created in {time.time() - t0:.0f} s")
        for d in ("/practice", "/start", "/work/edited"):
            self.sb.filesystem.make_directory(d)
        for fn in sorted(os.listdir(practice_dir)):
            if fn.endswith(".jsonl"):
                self.sb.filesystem.copy_from_local(f"{practice_dir}/{fn}", f"/practice/{fn}")
        for fn in sorted(os.listdir(start_dir)):
            self.sb.filesystem.copy_from_local(f"{start_dir}/{fn}", f"/start/{fn}")
        restored = 0
        for d, _, files in os.walk(self.mirror):
            for fn in files:
                if fn.startswith(".index") or fn.endswith(".tmp"):
                    continue
                rel = os.path.relpath(f"{d}/{fn}", self.mirror)
                parent = os.path.dirname(f"/work/{rel}")
                self.sb.filesystem.make_directory(parent)
                self.sb.filesystem.copy_from_local(f"{d}/{fn}", f"/work/{rel}")
                restored += 1
        if restored:
            self.log(f"restored {restored} files into /work from the local mirror")
        env = {"WSP_TEMPERATURE": str(self.cfg["temperature"]), "WSP_MAX_NEW": str(self.cfg["max_new"]),
               "WSP_GPU_MEMORY": str(self.cfg["gpu_memory"]), "WSP_KERNEL_GB": str(self.cfg["kernel_memory_gb"])}
        self.run("bash", "/harness/sandbox_start.sh", "all", env=env)
        self.gpu_ready = False
        self.wait_kernel()

    def terminate(self, why, sync=True):
        if self.alive():
            if sync:
                self.sync_down()
            self.sb.terminate()
            self.log(f"sandbox terminated ({why})")
        self.sb, self.gpu_ready = None, False

    # --- exec helpers ---

    def run(self, *args, stdin=None, timeout=600, env=None):
        """(returncode, stdout, stderr) of a command in the Sandbox, as root."""
        p = self.sb.exec(*args, timeout=timeout, env=env)
        if stdin is not None:
            p.stdin.write(stdin.encode() if isinstance(stdin, str) else stdin)
            p.stdin.write_eof()
            p.stdin.drain()
        out, err = p.stdout.read(), p.stderr.read()
        return p.wait(), out, err

    def util(self, *args, timeout=600):
        code, out, err = self.run("python3", "/harness/box_util.py", *args, timeout=timeout)
        if code != 0:
            raise RuntimeError(f"box_util {args[0]} failed: {err[-1500:]}")
        return json.loads(out.strip().splitlines()[-1])

    def exists(self, path):
        return self.util("exists", path)["exists"]

    def read_text(self, path):
        return self.sb.filesystem.read_bytes(path).decode()

    def write_text(self, path, text, atomic=True):
        if not atomic:
            self.sb.filesystem.write_bytes(text.encode(), path)
            return
        self.sb.filesystem.write_bytes(text.encode(), path + ".tmp")
        code, _, err = self.run("mv", path + ".tmp", path, timeout=60)
        if code:
            raise RuntimeError(f"could not move {path}.tmp into place: {err}")

    # --- kernel ---

    def kernel(self, code, timeout):
        """The kernel's reply {"output", "seconds"}; raises TimeoutError or ConnectionError."""
        rc, out, err = self.run("python3", "/harness/kernel_client.py", "/ctl/kernel.sock", str(timeout),
                                stdin=code, timeout=int(timeout) + 120)
        try:
            res = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise ConnectionError(f"kernel client gave no reply (exit {rc}): {err[-800:]}")
        if res.get("error") == "timeout":
            raise TimeoutError
        if "error" in res:
            raise ConnectionError(res.get("detail", "connection"))
        return res

    def kernel_alive(self):
        try:
            self.kernel("1", 30)
            return True
        except (TimeoutError, ConnectionError, OSError):
            return False

    def wait_kernel(self, limit=300):
        t0 = time.time()
        while time.time() - t0 < limit:
            if self.exists("/ctl/kernel.sock") and self.kernel_alive():
                return
            time.sleep(3)
        _, out, _ = self.run("tail", "-n", "40", "/logs/kernel.log", timeout=60)
        raise RuntimeError(f"the kernel did not start:\n{out}")

    def restart_kernel(self):
        self.run("bash", "/harness/sandbox_start.sh", "kernel",
                 env={"WSP_KERNEL_GB": str(self.cfg["kernel_memory_gb"])})
        self.wait_kernel()

    # --- GPU server ---

    def wait_gpu(self, limit=1200):
        if self.gpu_ready:
            return
        t0 = time.time()
        while time.time() - t0 < limit:
            if self.exists("/requests/server.ready"):
                self.gpu_ready = True
                self.log(f"GPU server ready ({time.time() - t0:.0f} s of waiting)")
                return
            if not self.gpu_alive():
                break
            time.sleep(5)
        raise RuntimeError(f"the GPU server did not start:\n{self.gpu_logs()}")

    def gpu_alive(self):
        code, _, _ = self.run("pgrep", "-f", "gpu_server.py", timeout=60)
        return code == 0

    def gpu_logs(self, n=80):
        _, out, _ = self.run("tail", "-n", str(n), "/logs/gpu_server.log", timeout=60)
        return out

    def restart_gpu(self):
        self.run("bash", "/harness/sandbox_start.sh", "gpu",
                 env={"WSP_TEMPERATURE": str(self.cfg["temperature"]), "WSP_MAX_NEW": str(self.cfg["max_new"]),
                      "WSP_GPU_MEMORY": str(self.cfg["gpu_memory"])})
        self.gpu_ready = False
        self.wait_gpu()

    def sample_gpu_memory(self):
        try:
            used = self.util("gpu_memory", timeout=60)["used_mib"]
            self.peak_gpu_mib = max(self.peak_gpu_mib, used)
            return used
        except Exception:  # noqa: BLE001 - a missed sample only weakens the peak estimate
            return None

    # --- grading and files ---

    def grade(self, raw_path, timeout=7200):
        code, out, err = self.run("python3", "-W", "ignore", "/harness/grade_run.py", raw_path, timeout=timeout,
                                  env={"PYTHONPATH": "/harness"})
        if code != 0:
            raise RuntimeError(f"grader failed: {err[-1500:]}")
        return [json.loads(l) for l in out.splitlines() if l.strip()]

    def sync_down(self):
        """Mirror /work's small files (edits, notes, the editor's own files) to the local run folder."""
        if not self.alive():
            return 0
        listing = self.util("list", "/work", str(MIRROR_MAX_BYTES))
        seen, copied = set(), 0
        index_path = f"{self.mirror}/.index.json"
        index = json.load(open(index_path)) if os.path.exists(index_path) else {}
        for rel, size, mtime in listing:
            seen.add(rel)
            if index.get(rel) == [size, mtime]:
                continue
            dest = f"{self.mirror}/{rel}"
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            self.sb.filesystem.copy_to_local(f"/work/{rel}", dest + ".tmp")
            os.replace(dest + ".tmp", dest)
            index[rel] = [size, mtime]
            copied += 1
        for rel in list(index):  # files the editor deleted (e.g. drop_edit) leave the mirror too
            if rel not in seen:
                try:
                    os.remove(f"{self.mirror}/{rel}")
                except FileNotFoundError:
                    pass
                index.pop(rel)
        json.dump(index, open(index_path, "w"))
        return copied
