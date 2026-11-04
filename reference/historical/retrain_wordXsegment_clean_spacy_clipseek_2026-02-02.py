# -*- coding: utf-8 -*-
"""
retrain_wordXsegment_clean_spacy_clipseek.py

Goal: improve "clip-seeking" while keeping the same checkpoint logic as your previous script.
Key additions:
- grad_accum (bigger effective batch -> more negatives)
- streaming shuffle buffer for IterableDataset
- optional cap on K (max_clips_per_item) to control padding/VRAM
- MIL tau annealing (becomes more max-like over time)
- eval metric: clip_conf (how peaky is the within-bag choice)

IMPORTANT: This script will NOT overwrite your previous run outputs because it creates a NEW out_dir
with a timestamp suffix by default.
"""

import os
import json
import time
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader


# =========================
# Config
# =========================
@dataclass
class Cfg:
    # INPUT: shards (already cleaned via spaCy)
    shards_dir: str = r"C:\SIGNARY_PIPELINE\04_TRAINING\train_shards_wordXsegment_clean_spacy"
    shard_glob: str = "train_shard_*.pt"

    # OUTPUT (base). Actual run folder becomes: out_dir_base\\run_<timestamp>
    out_dir_base: str = r"C:\SIGNARY_PIPELINE\04_TRAINING\wordXsegment_clean_spacy_run"
    run_name: str = ""  # leave empty to auto-generate timestamped name

    # Train (8GB VRAM friendly defaults)
    batch_size: int = 32
    grad_accum: int = 8                 # effective batch = batch_size * grad_accum (here 256)
    num_workers: int = 2
    lr: float = 1e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    amp: bool = True

    # Steps (step = optimizer step, not micro step)
    max_steps: int = 15000
    log_every: int = 50
    save_every: int = 2000
    eval_every: int = 1000
    eval_batches: int = 80
    eval_seed: int = 2026

    # MIL + InfoNCE
    temp: float = 0.07                  # InfoNCE temperature (lower -> harder negatives)

    mil_tau_start: float = 0.10         # start tau for MIL pooling
    mil_tau_end: float = 0.05           # end tau (more "max"-like => more clip-seeking)
    mil_tau_warmup_steps: int = 6000    # linearly anneal tau over these steps

    # Data sanity
    min_clips_per_item: int = 2
    max_clips_per_item: int = 32        # cap K to stabilize padding + VRAM (your K=9-17 so safe)
    shuffle_buffer: int = 4096          # streaming shuffle buffer (0 disables)

    # Early stop
    patience_evals: int = 6
    min_improve: float = 0.002

    # Misc
    seed: int = 1337


# =========================
# Utils
# =========================
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save_json(path: str, obj: Any):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def atomic_torch_save(obj: Any, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_items_from_shard(shard_path: Path) -> List[Dict[str, Any]]:
    data = torch.load(str(shard_path), map_location="cpu")
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "items" in data and isinstance(data["items"], list):
        return data["items"]
    if isinstance(data, dict):
        return [data]
    return []


def linear_anneal(step: int, start: float, end: float, warmup: int) -> float:
    if warmup <= 0:
        return end
    a = min(1.0, max(0.0, step / float(warmup)))
    return start + (end - start) * a


# =========================
# Dataset (Iterable) with shuffle buffer
# =========================
class ShardStream(IterableDataset):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.shards = sorted(Path(cfg.shards_dir).glob(cfg.shard_glob))
        if not self.shards:
            raise FileNotFoundError(f"No shards in {cfg.shards_dir} with glob={cfg.shard_glob}")

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        shards = self.shards
        if worker is not None:
            shards = shards[worker.id::worker.num_workers]

        # Deterministic but different per worker
        rng = random.Random(self.cfg.seed + (0 if worker is None else worker.id * 10007))

        buf: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]] = []
        B = int(self.cfg.shuffle_buffer)

        def maybe_yield_from_buffer():
            if B <= 0:
                return None
            if len(buf) < B:
                return None
            j = rng.randrange(len(buf))
            item = buf[j]
            buf[j] = buf[-1]
            buf.pop()
            return item

        for sp in shards:
            items = load_items_from_shard(sp)
            # cheap per-shard shuffle
            rng.shuffle(items)

            for it in items:
                text = it.get("text", None)
                video = it.get("video", None)
                meta = it.get("meta", {}) or {}

                if not (isinstance(text, torch.Tensor) and isinstance(video, torch.Tensor)):
                    continue
                if text.ndim != 1 or text.numel() != 768:
                    continue
                if video.ndim != 2 or video.shape[1] != 768:
                    continue

                K = int(video.shape[0])
                if K < self.cfg.min_clips_per_item:
                    continue

                # Cap K to control padding/VRAM.
                if self.cfg.max_clips_per_item and K > self.cfg.max_clips_per_item:
                    idx = torch.randperm(K)[: self.cfg.max_clips_per_item]
                    video = video[idx]

                item = (text, video, meta)

                if B > 0:
                    buf.append(item)
                    popped = maybe_yield_from_buffer()
                    if popped is not None:
                        yield popped
                else:
                    yield item

        # drain buffer
        if B > 0:
            rng.shuffle(buf)
            for item in buf:
                yield item


def collate(batch):
    B = len(batch)
    maxK = max(int(v.shape[0]) for (_, v, _) in batch)

    texts = torch.stack([t.float() for (t, _, _) in batch], dim=0)  # (B,768)
    vids = torch.zeros((B, maxK, 768), dtype=torch.float16)         # (B,K,768)
    mask = torch.zeros((B, maxK), dtype=torch.bool)                 # (B,K)
    metas = []

    for i, (_, v, m) in enumerate(batch):
        K = int(v.shape[0])
        vids[i, :K] = v.to(torch.float16)
        mask[i, :K] = True
        metas.append(m)

    return texts, vids, mask, metas


# =========================
# Model
# =========================
class MILAlign(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.text_proj = nn.Linear(dim, dim)
        self.vid_proj = nn.Linear(dim, dim)

    def forward_text(self, x):
        x = x.float()
        return F.normalize(self.text_proj(x), dim=-1)

    def forward_video(self, v):
        v = v.float()
        return F.normalize(self.vid_proj(v), dim=-1)


def mil_infonce(text_emb, vid_emb, mask, temp: float, tau: float):
    """
    text_emb: (B,D)
    vid_emb:  (B,K,D)
    mask:     (B,K) bool
    Pooled sim S(i,j) = MIL logsumexp over clips of bag j, then InfoNCE over batch.
    """
    B, K, D = vid_emb.shape

    # sim[i,j,k] = dot(text_i, vid_jk)
    sim = torch.einsum("id,jkd->ijk", text_emb.float(), vid_emb.float())

    # mask invalid clips in each bag j
    mask_j = mask.unsqueeze(0).expand(B, B, K)
    sim = sim.masked_fill(~mask_j, -1e4)

    pooled = tau * torch.logsumexp(sim / tau, dim=2)  # (B,B)
    logits = pooled / temp
    target = torch.arange(B, device=logits.device)

    loss = F.cross_entropy(logits, target)
    return loss, pooled.detach()


@torch.no_grad()
def eval_vs_shuffle(model, dl, cfg: Cfg, device: str, step: int) -> Dict[str, float]:
    model.eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(cfg.eval_seed)

    tau = linear_anneal(step, cfg.mil_tau_start, cfg.mil_tau_end, cfg.mil_tau_warmup_steps)

    def metrics(pooled: torch.Tensor) -> Dict[str, float]:
        B = pooled.shape[0]
        ranks = torch.argsort(pooled, dim=1, descending=True)
        target = torch.arange(B, device=pooled.device).unsqueeze(1)

        top1 = (ranks[:, :1] == target).any(dim=1).float().mean().item()
        top5 = (ranks[:, :5] == target).any(dim=1).float().mean().item()

        diag = pooled.diag()
        off = pooled.masked_fill(torch.eye(B, device=pooled.device).bool(), 0.0)
        off_mean = off.sum() / (B * (B - 1))
        diag_gap = (diag.mean() - off_mean).item()

        topk = ranks[:, :5].reshape(-1)
        counts = torch.bincount(topk, minlength=B).float()
        counts = counts / counts.sum().clamp_min(1.0)
        k = max(1, int(0.05 * B))
        hub_share = torch.topk(counts, k=k).values.sum().item()
        return dict(top1=top1, top5=top5, diag_gap=diag_gap, hub_share=hub_share)

    def clip_confidence(text_emb, vid_emb, mask) -> float:
        """
        For the *positive* bag only: p(k) = softmax(dot(text_i, vid_i,k) / tau)
        Return mean(max_k p(k)). Higher => more 'clip-seeking' / peaky choice.
        """
        B, K, D = vid_emb.shape
        sim_pos = torch.einsum("id,ikd->ik", text_emb.float(), vid_emb.float())
        sim_pos = sim_pos.masked_fill(~mask, -1e4)
        p = torch.softmax(sim_pos / max(1e-6, tau), dim=1)

        # renormalize on valid clips only
        denom = (p * mask.float()).sum(dim=1).clamp_min(1e-6)
        p = p / denom.unsqueeze(1)

        return p.max(dim=1).values.mean().item()

    real = []
    shuf = []
    clip_confs = []

    it = iter(dl)
    for _ in range(cfg.eval_batches):
        try:
            text, vids, mask, _ = next(it)
        except StopIteration:
            break

        text = text.to(device)
        vids = vids.to(device)
        mask = mask.to(device)

        t = model.forward_text(text)
        v = model.forward_video(vids)

        _, pooled = mil_infonce(t, v, mask, cfg.temp, tau)
        real.append(metrics(pooled))
        clip_confs.append(clip_confidence(t, v, mask))

        perm = torch.randperm(pooled.shape[1], generator=rng, device=device)
        pooled_sh = pooled[:, perm]
        shuf.append(metrics(pooled_sh))

    def mean(key, arr):
        return float(sum(d[key] for d in arr) / max(1, len(arr)))

    out = {
        "tau": float(tau),
        "top1": mean("top1", real),
        "top5": mean("top5", real),
        "diag_gap": mean("diag_gap", real),
        "hub_share": mean("hub_share", real),
        "top1_shuf": mean("top1", shuf),
        "top5_shuf": mean("top5", shuf),
        "diag_gap_shuf": mean("diag_gap", shuf),
        "hub_share_shuf": mean("hub_share", shuf),
        "clip_conf": float(sum(clip_confs) / max(1, len(clip_confs))),
    }
    out["top5_deltapp"] = (out["top5"] - out["top5_shuf"]) * 100.0
    out["diag_delta"] = out["diag_gap"] - out["diag_gap_shuf"]
    return out


# =========================
# Train
# =========================
def main():
    cfg = Cfg()

    # --- Make a NEW run directory so we don't overwrite prior checkpoints ---
    if not cfg.run_name:
        ts = time.strftime("%Y-%m-%d_%H%M%S")
        cfg.run_name = f"run_clipseek_{ts}"
    out_dir = os.path.join(cfg.out_dir_base, cfg.run_name)
    os.makedirs(out_dir, exist_ok=True)

    atomic_save_json(os.path.join(out_dir, "config.json"), asdict(cfg))

    print("\n================ CONFIG ================")
    for k, v in sorted(asdict(cfg).items()):
        print(f"{k:>24s}: {v}")
    print(f"{'out_dir':>24s}: {out_dir}")
    print("========================================\n")

    set_seed(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[DEVICE] {device}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[GPU] {props.name} | VRAM={props.total_memory/1024**3:.2f} GB")

    ds = ShardStream(cfg)
    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=collate,
        drop_last=True,
    )

    model = MILAlign(768).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and device == "cuda"))

    best_score = -1e9
    best_step = -1
    no_improve = 0

    train_log = open(os.path.join(out_dir, "train_log.jsonl"), "a", encoding="utf-8")
    eval_log = open(os.path.join(out_dir, "eval_log.jsonl"), "a", encoding="utf-8")

    step = 0            # optimizer steps
    seen = 0
    t0 = time.time()

    it = iter(dl)
    while step < cfg.max_steps:
        step += 1
        opt.zero_grad(set_to_none=True)

        tau = linear_anneal(step, cfg.mil_tau_start, cfg.mil_tau_end, cfg.mil_tau_warmup_steps)

        loss_acc = 0.0
        micro_seen = 0

        # ---- gradient accumulation ----
        for _ in range(cfg.grad_accum):
            try:
                text, vids, mask, _ = next(it)
            except StopIteration:
                it = iter(dl)
                text, vids, mask, _ = next(it)

            micro_seen += int(text.shape[0])

            text = text.to(device, non_blocking=True)
            vids = vids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(scaler.is_enabled())):
                t = model.forward_text(text)
                v = model.forward_video(vids)
                loss, _ = mil_infonce(t, v, mask, cfg.temp, tau)
                loss = loss / float(cfg.grad_accum)

            scaler.scale(loss).backward()
            loss_acc += float(loss.detach().cpu().item())

        seen += micro_seen

        if cfg.grad_clip and cfg.grad_clip > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        scaler.step(opt)
        scaler.update()

        if step % cfg.log_every == 0:
            dt = max(1e-6, time.time() - t0)
            sps = seen / dt
            row = {
                "step": step,
                "loss": float(loss_acc),
                "tau": float(tau),
                "sps": float(sps),
                "seen": int(seen),
                "effective_batch": int(cfg.batch_size * cfg.grad_accum),
            }
            train_log.write(json.dumps(row, ensure_ascii=False) + "\n")
            train_log.flush()
            print(f"[TRAIN] step={step:6d} loss={row['loss']:.4f} tau={tau:.4f} effB={row['effective_batch']} sps={sps:.2f}")

        if step % cfg.eval_every == 0:
            ev = eval_vs_shuffle(model, dl, cfg, device, step)

            # score: +top5Δpp, +diag_gap, -hub_share, +clip_conf
            score = (ev["top5_deltapp"] * 1.0) + (ev["diag_gap"] * 100.0) - (ev["hub_share"] * 10.0) + (ev["clip_conf"] * 10.0)

            row = {"step": step, "score": float(score), **ev}
            eval_log.write(json.dumps(row, ensure_ascii=False) + "\n")
            eval_log.flush()

            print(f"[EVAL] step={step:6d} top5Δpp={ev['top5_deltapp']:.2f}  diag={ev['diag_gap']:.4f}  hub={ev['hub_share']:.3f}  clipConf={ev['clip_conf']:.3f}  tau={ev['tau']:.3f}  score={score:.3f}")

            if score > best_score + cfg.min_improve:
                best_score = score
                best_step = step
                no_improve = 0
                best_path = os.path.join(out_dir, "best.pt")
                atomic_torch_save(
                    {"model": model.state_dict(),
                     "meta": {"step": step, "best_score": float(best_score), "cfg": asdict(cfg)}},
                    best_path,
                )
                print(f"[BEST] score={best_score:.3f} @ step={best_step} -> {best_path}")
            else:
                no_improve += 1
                print(f"[EARLY] no improve ({no_improve}/{cfg.patience_evals}) best={best_score:.3f} @ step={best_step}")
                if no_improve >= cfg.patience_evals:
                    print("[EARLY] stopping.")
                    break

        # ---- Same checkpoint naming scheme as your previous script ----
        if step % cfg.save_every == 0:
            ckpt_path = os.path.join(out_dir, f"ckpt_step_{step:07d}.pt")
            atomic_torch_save(
                {"model": model.state_dict(),
                 "meta": {"step": step, "best_score": float(best_score), "cfg": asdict(cfg)}},
                ckpt_path,
            )
            print(f"[SAVE] {ckpt_path}")

    final_path = os.path.join(out_dir, f"final_step_{step:07d}.pt")
    atomic_torch_save(
        {"model": model.state_dict(),
         "meta": {"step": step, "best_score": float(best_score), "cfg": asdict(cfg)}},
        final_path,
    )

    train_log.close()
    eval_log.close()

    print(f"[DONE] saved final: {final_path}")
    print(f"[DONE] best_score={best_score:.3f} @ step={best_step}")
    print(f"[DONE] run_dir: {out_dir}")


if __name__ == "__main__":
    main()
