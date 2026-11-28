"""Where SFT changed the weights, and how alike the two seeds' changes are (DESIGN.md #17 yardstick). CPU only.

    modal run src/sft_delta.py::main

Writes /vol/results/sft_delta.json: per-tensor relative change for each seed, cosine(seed1 delta, seed2 delta)
per tensor and overall (language model only), and both on the WSP run-2 footprint.
"""

import json
from pathlib import Path

import modal

from modal_app import VOL, app, image, volume

with image.imports():
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

BASE_DIR = f"{VOL}/hf_cache/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
WSP_TENSOR = "model.language_model.layers.17.linear_attn.out_proj.weight"


@app.function(cpu=8.0, memory=49152, timeout=3600)
def delta() -> dict:
    volume.reload()
    idx = json.loads((Path(BASE_DIR) / "model.safetensors.index.json").read_text())["weight_map"]
    s1 = load_file(f"{VOL}/sft/seed1/final/model.safetensors")
    s2 = load_file(f"{VOL}/sft/seed2/final/model.safetensors")
    names = sorted(n for n in s1 if n.startswith("model.language_model."))
    per, dot, n1, n2, nb = {}, 0.0, 0.0, 0.0, 0.0
    files = {}
    for name in names:
        f = idx[name]
        if f not in files:
            files[f] = safe_open(str(Path(BASE_DIR) / f), "pt")
        b = files[f].get_tensor(name).double()  # float64: float32 sums over the 254M-entry embedding drift past 1
        d1, d2 = s1[name].double() - b, s2[name].double() - b
        dd, a, c = float((d1 * d2).sum()), float((d1 * d1).sum()), float((d2 * d2).sum())
        dot, n1, n2, nb = dot + dd, n1 + a, n2 + c, nb + float((b * b).sum())
        per[name] = {"rel1": float(d1.norm() / (b.norm() + 1e-30)), "rel2": float(d2.norm() / (b.norm() + 1e-30)),
                     "cos12": dd / (a ** 0.5 * c ** 0.5 + 1e-30), "numel": b.numel()}
        if name == WSP_TENSOR:
            w = torch.from_numpy(np.load(f"{VOL}/wsp_submissions/wsp-sft-2/{name}.npy")).double()
            mask = (w - s1[name].double()) != 0
            m1, m2 = d1[mask], d2[mask]
            per[name]["cos12_on_wsp_footprint"] = float((m1 * m2).sum() / (m1.norm() * m2.norm() + 1e-30))
    rel = sorted(per.items(), key=lambda kv: -kv[1]["rel1"])
    by_kind = {}
    for name, v in per.items():
        kind = name.split(".layers.")[1].split(".", 1)[1] if ".layers." in name else name.split("language_model.")[1]
        by_kind.setdefault(kind, []).append(v["rel1"])
    out = {"overall_cos_seed1_seed2": dot / (n1 ** 0.5 * n2 ** 0.5),
           "overall_rel_change": {"seed1": (n1 / nb) ** 0.5, "seed2": (n2 / nb) ** 0.5},
           "wsp_tensor": per[WSP_TENSOR],
           "top10_tensors_by_rel_change_seed1": [(k, round(v["rel1"], 4), round(v["cos12"], 3)) for k, v in rel[:10]],
           "median_rel_change_by_kind": {k: float(np.median(v)) for k, v in sorted(by_kind.items())},
           "median_cos12": float(np.median([v["cos12"] for v in per.values()])),
           "per_tensor": per}
    (Path(VOL) / "results" / "sft_delta.json").write_text(json.dumps(out, indent=1))
    volume.commit()
    return {k: v for k, v in out.items() if k != "per_tensor"}


@app.local_entrypoint()
def main():
    print(json.dumps(delta.remote(), indent=1))
