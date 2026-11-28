"""Modal side of the WSP harness (DESIGN.md #14): the image and the per-run Sandbox.

One Sandbox per editing run holds, like XLRA's two Docker containers did on one machine:
  - the GPU server (harness/gpu_server.py: vLLM + a Hugging Face copy, on the H100), as root;
  - the editor's Python kernel (harness/kernel_server.py), as the unprivileged user `agent`,
    with CUDA hidden, so it cannot run the model or reach the GPU server's request folder.
The Sandbox has no network and mounts no Volume, so nothing on code-wsp-vol (benchmark
samples, SFT results) is visible to the editor. The model is baked into the image. The local
driver (harness/driver.py) talks to it with sandbox exec and file calls.

    modal run src/wsp_modal.py::check     CPU: vLLM / transformers APIs the harness relies on
"""

import json

import modal

from modal_app import BASE_MODEL, REPO, _requirements, app, volume

BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"  # the snapshot on code-wsp-vol (src/modal_app.py::download_base)
SANDBOX_APP = "code-wsp-wsp"


def _copy_model_from_volume(path: str):
    """Image build step: copy an HF checkpoint folder from code-wsp-vol into /model."""
    import shutil

    src = f"/vol/{path.lstrip('/')}"
    import os

    # The harness reads tensor names from the index (gpu_server, kernel_prelude, wsp_ext).
    assert os.path.exists(f"{src}/model.safetensors.index.json"), f"{src} has no model.safetensors.index.json"
    shutil.copytree(src, "/model")


def wsp_image(model: str = "base", harness: str = "harness") -> modal.Image:
    """The run's image. model: "base" (Qwen3.5-0.8B-Base at BASE_REVISION) or a checkpoint folder on
    code-wsp-vol (e.g. an SFT model for arm 5), copied in at build time so the Sandbox needs no Volume.
    harness: the repo folder mounted as /harness ("harness", or "harness_xlra" for XLRA's pilot-10 setup)."""
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(*_requirements())
        .apt_install("procps")  # pgrep / pkill for the driver
        # The kernel's analysis libraries named in prompt.txt (numpy, sympy, networkx, safetensors come with the rest).
        .uv_pip_install("scipy==1.18.1", "scikit-learn==1.9.1", "pandas==3.1.1")
        .env({"HF_HUB_DISABLE_XET": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"})
        .run_commands("useradd -m -u 1000 agent")
    )
    if model == "base":
        img = img.run_commands(
            "python -c \"from huggingface_hub import snapshot_download; "
            f"snapshot_download('{BASE_MODEL}', revision='{BASE_REVISION}', local_dir='/model')\""
        )
    else:
        # The build step imports this module, so its source (and modal_app's) must be in the image first.
        img = img.add_local_python_source("modal_app", "jobs", "wsp_modal", copy=True).run_function(
            _copy_model_from_volume, args=(model,), volumes={"/vol": volume})
    return img.env({"HF_HUB_OFFLINE": "1"}).add_local_dir(REPO / harness, "/harness", copy=True)


def create_sandbox(name: str, model: str = "base", gpu: str = "H100", timeout_h: float = 23.0,
                   harness: str = "harness"):
    """A new Sandbox for run `name` (named, so a restarted driver can find it again)."""
    sb_app = modal.App.lookup(SANDBOX_APP, create_if_missing=True)
    return modal.Sandbox.create(
        "sleep", "infinity", app=sb_app, name=name, image=wsp_image(model, harness), gpu=gpu,
        cpu=8.0, memory=65536, timeout=int(timeout_h * 3600), block_network=True,
    )


def find_sandbox(name: str):
    """The running Sandbox for run `name`, or None."""
    try:
        sb = modal.Sandbox.from_name(SANDBOX_APP, name)
    except Exception:  # noqa: BLE001 - not found (or already gone)
        return None
    return sb if sb.poll() is None else None


@app.function(cpu=2.0, memory=8192, timeout=900)
def check() -> dict:
    """Check the library APIs the harness relies on, without a GPU."""
    import inspect

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs

    fields = set(getattr(EngineArgs, "__dataclass_fields__", {}))
    out = {
        "vllm": vllm.__version__,
        "EngineArgs.worker_extension_cls": "worker_extension_cls" in fields,
        "EngineArgs.language_model_only": "language_model_only" in fields,
        "LLM.collective_rpc": hasattr(LLM, "collective_rpc"),
        "LLM.reset_prefix_cache": hasattr(LLM, "reset_prefix_cache"),
        "SamplingParams.seed": "seed" in inspect.signature(SamplingParams).parameters
        or "seed" in getattr(SamplingParams, "__struct_fields__", ()),
    }
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: F401

    out["transformers Qwen3_5ForCausalLM"] = True
    out["load_weights in vLLM model"] = "load_weights" in open(inspect.getsourcefile(LLM)).read() or "see GPU smoke"
    return out


@app.local_entrypoint()
def main():
    print(json.dumps(check.remote(), indent=1))
