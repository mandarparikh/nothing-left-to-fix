"""Shared Modal setup: the image (software snapshot) and volumes (storage).

- code-wsp-vol: this project's outputs (model, checkpoints, samples, heartbeats).
- ncm-vol: source docstring->body pairs, mounted read-only.

Check both work, on CPU only:
    modal run src/modal_app.py::check
Download the base model to the volume:
    modal run src/modal_app.py::download_base
"""

from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
VOL = "/vol"          # code-wsp-vol
NCM_VOL = "/ncm"      # ncm-vol (source data only)
BASE_MODEL = "Qwen/Qwen3.5-0.8B-Base"


def _requirements() -> list[str]:
    # Only readable locally; inside the container the image is already built.
    if not modal.is_local():
        return []
    lines = (REPO / "requirements.txt").read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*_requirements())
    .env({"HF_HOME": f"{VOL}/hf_cache", "HF_HUB_DISABLE_XET": "1"})
    .add_local_dir(REPO / "configs", "/root/configs")
    .add_local_dir(REPO / "src", "/root/src", ignore=["__pycache__", "__pycache__/**"])
    .add_local_python_source("modal_app", "jobs")
)

volume = modal.Volume.from_name("code-wsp-vol", create_if_missing=True)
ncm_volume = modal.Volume.from_name("ncm-vol").read_only()

app = modal.App("code-wsp", image=image, volumes={VOL: volume, NCM_VOL: ncm_volume})


@app.function(cpu=1.0, memory=4096, timeout=600, secrets=[modal.Secret.from_name("huggingface")])
def check():
    """Print package versions, load the Qwen tokenizer, see ncm-vol, write to code-wsp-vol."""
    from importlib.metadata import version

    for p in ("torch", "vllm", "transformers", "flash-linear-attention", "fla-core",
              "evalplus", "wandb", "modal"):
        print(f"{p}: {version(p)}")

    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    cfg = AutoConfig.from_pretrained(BASE_MODEL)
    print(f"tokenizer vocab: {len(tok)}  model_type: {cfg.model_type}")
    print("encode test:", tok.encode("def add(a, b):\n    return a + b"))

    src = Path(NCM_VOL) / "data/code_v2"
    print("ncm-vol /data/code_v2:", sorted(p.name for p in src.iterdir()) if src.exists() else "MISSING")

    marker = Path(VOL) / "setup_check.txt"
    marker.write_text("volume ok\n")
    volume.commit()
    print(f"volume write: ok ({marker})")


@app.function(cpu=2.0, memory=8192, timeout=1800, secrets=[modal.Secret.from_name("huggingface")])
def download_base():
    """Snapshot the base model into the volume once; every arm loads from here."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(BASE_MODEL)
    files = sorted(p.name for p in Path(path).iterdir())
    print(f"downloaded to {path}: {files}")
    volume.commit()


POST_MODEL = "Qwen/Qwen3.5-0.8B"  # post-trained, for the XLRA add-on
POST_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"  # XLRA paper/data/environment.json
POST_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"  # their weights file
POST_DIR = f"{VOL}/models/qwen3.5-0.8b-post"


@app.function(cpu=2.0, memory=8192, timeout=1800, secrets=[modal.Secret.from_name("huggingface")])
def download_post():
    """Snapshot the post-trained model at XLRA's revision into POST_DIR and check its weights hash."""
    import hashlib

    from huggingface_hub import snapshot_download

    snapshot_download(POST_MODEL, revision=POST_REVISION, local_dir=POST_DIR)
    files = sorted(p.name for p in Path(POST_DIR).iterdir())
    w = Path(POST_DIR) / "model.safetensors-00001-of-00001.safetensors"
    h = hashlib.sha256(w.read_bytes()).hexdigest()
    print(f"{POST_DIR}: {files}\nsha256 {h} {'MATCHES' if h == POST_SHA256 else 'DIFFERS from'} XLRA's")
    assert h == POST_SHA256, "weights differ from XLRA's"
    volume.commit()
