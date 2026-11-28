"""Build the SFT set: GPT-2 token rows on ncm-vol -> text -> Qwen tokens, prompt masked. CPU only.

    modal run src/sft_data.py::main

Output in /vol/sft_data/{train,valid}.npz: tokens (uint32, all sequences joined), starts, prompt_lens.
"""

import json
from pathlib import Path

import modal

from modal_app import BASE_MODEL, app, image, volume

with image.imports():
    import numpy as np
    import yaml

GPT2_PAD, GPT2_EOS = 50257, 50256


def rows(path: Path, width: int):
    return np.memmap(path, dtype=np.uint16, mode="r").reshape(-1, width)


def strip(row, stop):
    """Token ids up to (not including) the first `stop` id."""
    hit = np.flatnonzero(row == stop)
    return row[: hit[0]] if len(hit) else row


@app.function(cpu=16.0, memory=65536, timeout=4 * 3600, secrets=[modal.Secret.from_name("huggingface")])
def build() -> dict:
    from transformers import AutoTokenizer

    from jobs import Job

    cfg = yaml.safe_load(Path("/root/configs/sft.yaml").read_text())["data"]
    src, out = Path(cfg["source"]), Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    job = Job("sft_data", volume)
    try:
        gpt2 = AutoTokenizer.from_pretrained("gpt2")
        qwen = AutoTokenizer.from_pretrained(BASE_MODEL)
        eos = qwen.eos_token_id
        report = {"qwen_eos": qwen.eos_token, "qwen_eos_id": eos}
        rng = np.random.default_rng(cfg["subset_seed"])
        for split, n_pick in (("train", cfg["train_pairs"]), ("valid", cfg["valid_pairs"])):
            P, B = rows(src / f"prompts_{split}.bin", 512), rows(src / f"bodies_{split}.bin", 256)
            assert len(P) == len(B), (split, len(P), len(B))
            pick = np.sort(rng.choice(len(P), size=n_pick, replace=False))
            prompts = [gpt2.decode(strip(P[i], GPT2_PAD).tolist()) for i in pick]
            bodies = [gpt2.decode(strip(B[i], GPT2_EOS).tolist()) for i in pick]
            if split == "train":  # decoding must be lossless before we trust the text
                k = cfg["roundtrip_check"]
                same = sum(gpt2.encode(prompts[j]) == strip(P[i], GPT2_PAD).tolist()
                           and gpt2.encode(bodies[j]) == strip(B[i], GPT2_EOS).tolist()
                           for j, i in enumerate(pick[:k]))
                report["roundtrip_exact"] = same / k
                report["examples"] = [{"prompt": prompts[j], "body": bodies[j]} for j in range(3)]
            job.beat(f"{split}_decoded", force=True)
            p_ids = qwen(prompts, add_special_tokens=False)["input_ids"]
            b_ids = qwen(bodies, add_special_tokens=False)["input_ids"]
            seqs, plens, dropped = [], [], 0
            for p, b in zip(p_ids, b_ids):
                s = p + b + [eos]
                if len(s) > cfg["max_len"]:
                    dropped += 1
                    continue
                seqs.append(s)
                plens.append(len(p))
            lens = np.array([len(s) for s in seqs])
            np.savez(out / f"{split}.npz", tokens=np.concatenate([np.array(s, dtype=np.uint32) for s in seqs]),
                     starts=np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64),
                     prompt_lens=np.array(plens, dtype=np.int32))
            report[split] = {"source_rows": len(P), "picked": n_pick, "kept": len(seqs), "dropped_too_long": dropped,
                             "mean_len": float(lens.mean()), "p99_len": int(np.quantile(lens, 0.99)),
                             "body_tokens": int((lens - np.array(plens)).sum())}
        (out / "report.json").write_text(json.dumps(report, indent=1))
        job.done(**{k: v for k, v in report.items() if k != "examples"})
        return report
    except Exception:
        job.error()
        raise


@app.local_entrypoint()
def main():
    print(json.dumps(build.remote(), indent=1))
