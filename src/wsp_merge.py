"""Turn a WSP submission into gradeable checkpoints and the weight-change numbers (DESIGN.md #17). CPU only.

    modal run src/wsp_merge.py::main --run wsp-sft-2 --start /vol/sft/seed1/final
    modal run src/wsp_merge.py::main --run wsp-xlra-1 --start /vol/models/qwen3.5-0.8b-post   (XLRA add-on; the SFT columns then compare with post − Base)

Inputs: /vol/wsp_submissions/<run>/ (edited tensors as fp32 .npy + manifest.json, from ~/wsp-runs/<run>/submission).
Writes /vol/wsp_merged/<run>/{edited,random,revert}/ (full HF checkpoints) and /vol/results/<run>_weights.json:
  edited  start model with the WSP edit applied                    -> arm 5 (or arm 4) proper
  random  start + a random change on the same entries, same norm    -> control (c)
  revert  start with the edited entries set back to Base            -> how much SFT's change there mattered
"""

import json
import shutil
from pathlib import Path

import modal

from modal_app import VOL, app, image, volume

with image.imports():
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file

BASE_DIR = f"{VOL}/hf_cache/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


def base_tensor(name):
    idx = json.loads((Path(BASE_DIR) / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open
    with safe_open(str(Path(BASE_DIR) / idx[name]), "pt") as f:
        return f.get_tensor(name).float()


def write_index(folder):
    """model.safetensors.index.json, as src/sft.py writes it (the WSP harness reads tensor names from it)."""
    import struct
    f = Path(folder) / "model.safetensors"
    with open(f, "rb") as fh:
        header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    names = sorted(k for k in header if k != "__metadata__")
    (Path(folder) / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": f.stat().st_size}, "weight_map": {k: "model.safetensors" for k in names}}, indent=1))


def write_checkpoint(start: Path, out: Path, state: dict):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in start.iterdir():
        if f.is_file() and not f.name.startswith("model.safetensors"):  # skips the download's .cache folder
            shutil.copy(f, out / f.name)
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    write_index(out)


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


@app.function(cpu=8.0, memory=32768, timeout=3600)
def merge(run: str, start: str) -> dict:
    volume.reload()
    sub, start_dir = Path(VOL) / "wsp_submissions" / run, Path(start)
    names = [p.stem for p in sub.glob("*.npy")]
    # The weights file named in the start's index ("model.safetensors" for our SFT checkpoints;
    # the post-trained Qwen3.5-0.8B names it model.safetensors-00001-of-00001.safetensors)
    files = set(json.loads((start_dir / "model.safetensors.index.json").read_text())["weight_map"].values())
    assert len(files) == 1, files
    state = load_file(str(start_dir / files.pop()))
    rng = torch.Generator().manual_seed(0)
    report = {"run": run, "start": start, "tensors": {}}
    variants = {"edited": dict(state), "random": dict(state), "revert": dict(state)}
    for name in names:
        w0 = state[name].float()
        w1 = torch.from_numpy(np.load(sub / f"{name}.npy")).float()
        d_wsp = w1 - w0
        mask = d_wsp != 0
        b = base_tensor(name)
        d_sft = w0 - b  # SFT's change on this tensor (zero if start is Base)
        rand = torch.randn(w0.shape, generator=rng) * mask
        rand = rand * (d_wsp.norm() / rand.norm())
        variants["edited"][name] = w1.to(state[name].dtype)
        variants["random"][name] = (w0 + rand).to(state[name].dtype)
        variants["revert"][name] = torch.where(mask, b, w0).to(state[name].dtype)
        layer = name.split(".layers.")[1].split(".")[0] if ".layers." in name else None
        report["tensors"][name] = {
            "layer": layer, "shape": list(w0.shape), "changed_entries": int(mask.sum()),
            "share_of_tensor": float(mask.float().mean()),
            "wsp_rel_change": float(d_wsp.norm() / w0.norm()),
            "sft_rel_change_whole_tensor": float(d_sft.norm() / b.norm()),
            "sft_rel_change_on_footprint": float(d_sft[mask].norm() / (b[mask].norm() + 1e-30)),
            "wsp_norm_vs_sft_norm_on_footprint": float(d_wsp[mask].norm() / (d_sft[mask].norm() + 1e-30)),
            # > 0: WSP pushes further along SFT's change; < 0: WSP undoes it; ~0: unrelated
            "cos_wsp_vs_sft_on_footprint": cos(d_wsp[mask], d_sft[mask]),
            "cos_random_vs_sft_on_footprint": cos(rand[mask], d_sft[mask]),
            "wsp_rank": int(torch.linalg.matrix_rank(d_wsp)),
        }
    out_root = Path(VOL) / "wsp_merged" / run
    for v, st in variants.items():
        write_checkpoint(start_dir, out_root / v, st)
    (Path(VOL) / "results" / f"{run}_weights.json").write_text(json.dumps(report, indent=1))
    volume.commit()
    return report


@app.local_entrypoint()
def main(run: str, start: str):
    print(json.dumps(merge.remote(run, start), indent=1))
