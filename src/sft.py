"""Arm 3: full fine-tune of Qwen3.5-0.8B-Base on docstring->body pairs (configs/sft.yaml).

    modal run src/sft.py::smoke                 ~20 steps: memory, speed, checkpoint + resume
    modal run --detach src/sft.py::train --seed 1

Preemption: Modal restarts the function once; it resumes from /vol/sft/seed<N>/ckpt.pt.
Code errors: ERROR is written and a restart refuses to run (no silent retries).
Final weights: /vol/sft/seed<N>/final (HF format, fp32, same tensor names as the base snapshot).
"""

import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path

import modal

from modal_app import VOL, app, image, volume

with image.imports():
    import numpy as np
    import torch
    import torch.nn.functional as F
    import yaml

BASE_DIR = f"{VOL}/hf_cache/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
secrets = [modal.Secret.from_name("huggingface"), modal.Secret.from_name("wandb")]


def write_index(folder):
    """model.safetensors.index.json for a single-file checkpoint: the WSP harness reads tensor names from it."""
    import struct
    f = Path(folder) / "model.safetensors"
    with open(f, "rb") as fh:
        header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    names = sorted(k for k in header if k != "__metadata__")
    (Path(folder) / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": f.stat().st_size}, "weight_map": {k: "model.safetensors" for k in names}}, indent=1))
    return len(names)


def load_split(path):
    d = np.load(path)
    return d["tokens"], d["starts"], d["prompt_lens"]


def make_batch(tokens, starts, plens, idx, pad_id):
    """Right-padded ids, attention mask, and a mask of positions whose NEXT token is a body token."""
    seqs = [tokens[starts[i]: (starts[i + 1] if i + 1 < len(starts) else len(tokens))] for i in idx]
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), pad_id, dtype=np.int64)
    att = np.zeros((len(seqs), L), dtype=np.int64)
    tgt = np.zeros((len(seqs), L), dtype=bool)  # tgt[b, t] = predict ids[b, t+1]
    for b, (s, p) in enumerate(zip(seqs, (plens[i] for i in idx))):
        ids[b, : len(s)] = s
        att[b, : len(s)] = 1
        tgt[b, p - 1: len(s) - 1] = True
    return torch.from_numpy(ids), torch.from_numpy(att), torch.from_numpy(tgt)


def body_loss_sum(model, ids, att, tgt):
    """Sum of next-token losses over body positions; the output layer runs only there."""
    hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    h = hidden[tgt]
    targets = ids[:, 1:][tgt[:, :-1]]
    logits = model.get_output_embeddings()(h).float()
    return F.cross_entropy(logits, targets, reduction="sum"), int(tgt.sum())


def load_model():
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(BASE_DIR)
    cls = getattr(transformers, cfg.architectures[0])
    model = cls.from_pretrained(BASE_DIR, dtype=torch.float32).cuda()
    frozen = 0
    for name, p in model.named_parameters():
        if "visual" in name:
            p.requires_grad_(False)
            frozen += p.numel()
    return model, cls.__name__, frozen


def valid_loss(model, data, pad_id, micro):
    tokens, starts, plens = data
    total = n = 0
    with torch.no_grad():
        for i in range(0, len(starts), micro):
            ids, att, tgt = (x.cuda() for x in make_batch(tokens, starts, plens, range(i, min(i + micro, len(starts))), pad_id))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, k = body_loss_sum(model, ids, att, tgt)
            total += s.item()
            n += k
    return total / n


def run(seed: int, out: str, max_steps: int = 0, ckpt_every: int = 0, use_wandb: bool = True) -> dict:
    from jobs import Job

    volume.reload()
    cfg = yaml.safe_load(Path("/root/configs/sft.yaml").read_text())
    tc = cfg["train"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    job = Job(out.name if "smoke" in out.name else f"sft_seed{seed}", volume, every=180)
    if (job.dir / "ERROR").exists():
        raise RuntimeError(f"{job.dir}/ERROR exists from a previous attempt; not retrying (see it, then delete to rerun)")
    try:
        torch.manual_seed(seed)
        model, arch, frozen = load_model()
        pad_id = 0  # right padding, masked out of attention and loss, so the id never matters
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=tc["lr"], betas=tuple(tc["betas"]), weight_decay=tc["weight_decay"])
        train = load_split(Path(cfg["data"]["out"]) / "train.npz")
        valid = load_split(Path(cfg["data"]["out"]) / "valid.npz")
        n = len(train[1])
        order = np.random.default_rng(seed).permutation(n)
        total_steps = n // tc["batch"]
        warm = max(1, int(tc["warmup_frac"] * total_steps))
        lr_at = lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        stop = min(total_steps, max_steps) if max_steps else total_steps
        ckpt_every = ckpt_every or tc["ckpt_every"]

        step = 0
        ckpt = out / "ckpt.pt"
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cuda", weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            step = state["step"]
            print(f"resumed from step {step}")
        wb = None
        if use_wandb:
            import wandb
            run_id_file = out / "wandb_id"
            run_id = run_id_file.read_text() if run_id_file.exists() else uuid.uuid4().hex[:12]
            run_id_file.write_text(run_id)
            wb = wandb.init(project=tc["wandb_project"], name=f"sft_seed{seed}", id=run_id, resume="allow",
                            config={**cfg, "seed": seed, "arch": arch, "frozen_params": frozen})
            (out / "wandb_url").write_text(wb.url)
        micro = tc["micro_batch"]
        model.train()
        t0, tok_count = time.time(), 0
        while step < stop:
            idx = order[step * tc["batch"]: (step + 1) * tc["batch"]]
            batches = [make_batch(*train, idx[i: i + micro], pad_id) for i in range(0, len(idx), micro)]
            n_tgt = sum(int(b[2].sum()) for b in batches)
            loss_total = 0.0
            for ids, att, tgt in batches:
                ids, att, tgt = ids.cuda(), att.cuda(), tgt.cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s, _ = body_loss_sum(model, ids, att, tgt)
                (s / n_tgt).backward()
                loss_total += s.item()
                tok_count += int(att.sum())
            loss = loss_total / n_tgt
            if not math.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss} at step {step}")
            gnorm = torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"]).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tps = tok_count / (time.time() - t0)
            log = {"loss": loss, "lr": sched.get_last_lr()[0], "grad_norm": gnorm, "tokens_per_s": tps,
                   "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9}
            if step % tc["eval_every"] == 0 or step == stop:
                model.eval()
                log["valid_loss"] = valid_loss(model, valid, pad_id, micro)
                model.train()
            if wb:
                wb.log(log, step=step)
            job.beat(step, total=stop, **log)
            if step % ckpt_every == 0 and step < stop:
                tmp = out / "ckpt.pt.tmp"
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step}, tmp)
                os.replace(tmp, ckpt)
                volume.commit()
        final = out / "final"
        model.save_pretrained(final, safe_serialization=True)
        for f in Path(BASE_DIR).iterdir():  # tokenizer + processor files, so vLLM loads it like the base snapshot
            if not f.name.startswith("model") and not (final / f.name).exists():
                shutil.copy(f, final / f.name)
        write_index(final)
        summary = {"seed": seed, "steps": step, "final_loss": loss, "valid_loss": log.get("valid_loss"),
                   "tokens_per_s": tps, "gpu_peak_gb": log["gpu_peak_gb"], "frozen_params": frozen,
                   "wandb": wb.url if wb else None, "final": str(final)}
        if wb:
            wb.finish()
        job.done(**summary)
        return summary
    except Exception:
        job.error()
        raise


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=24 * 3600, secrets=secrets,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def train_remote(seed: int) -> dict:
    return run(seed, f"{VOL}/sft/seed{seed}")


@app.function(gpu="H100", cpu=8.0, memory=65536, timeout=3600, secrets=secrets)
def smoke_remote(max_steps: int, resume_test: bool) -> dict:
    out = f"{VOL}/sft/smoke"
    if not resume_test:
        shutil.rmtree(out, ignore_errors=True)
        shutil.rmtree(f"{VOL}/runs/smoke", ignore_errors=True)
    return run(1, out, max_steps=max_steps, ckpt_every=5, use_wandb=False)


@app.local_entrypoint()
def smoke():
    """12 steps with a checkpoint at 5 and 10, then a second call that must resume from step 10 and run to 14."""
    print(json.dumps(smoke_remote.remote(12, False), indent=1))
    print(json.dumps(smoke_remote.remote(14, True), indent=1))


@app.function(cpu=1.0, timeout=300, secrets=secrets)
def wandb_check() -> str:
    import wandb
    wb = wandb.init(project="code-wsp", name="wandb_check", id=uuid.uuid4().hex[:12], config={"check": True})
    wb.log({"x": 1.0}, step=1)
    url = wb.url
    wb.finish()
    return url


@app.function(cpu=1.0, memory=2048, timeout=600)
def index_remote(folders: list) -> dict:
    volume.reload()
    out = {f: write_index(f) for f in folders}
    volume.commit()
    return out


@app.local_entrypoint()
def index(folders: str = "/vol/sft/seed1/final,/vol/sft/seed2/final"):
    print(index_remote.remote(folders.split(",")))


@app.local_entrypoint()
def check_wandb():
    print(wandb_check.remote())


@app.local_entrypoint()
def train(seed: int):
    print(json.dumps(train_remote.remote(seed), indent=1))
