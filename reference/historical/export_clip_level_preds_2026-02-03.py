import os
import csv
import glob
import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------
# Model = el mismo del training clipseek (MILAlign 768->768)
# ------------------------
class MILAlign(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.text_proj = nn.Linear(dim, dim)
        self.vid_proj = nn.Linear(dim, dim)

    def forward_text(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return F.normalize(self.text_proj(x), dim=-1)

    def forward_video(self, v: torch.Tensor) -> torch.Tensor:
        v = v.float()
        return F.normalize(self.vid_proj(v), dim=-1)


def load_state_dict_flex(ckpt_path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt["model"]
    if isinstance(ckpt, dict):
        # por si guardaste directo el state_dict
        # (ojo: entonces debe tener keys como text_proj.weight)
        return ckpt
    raise ValueError("Checkpoint no reconocido (no es dict).")


def safe_str(x: Any) -> str:
    return "" if x is None else str(x)


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def safe_token(meta: Dict[str, Any]) -> str:
    for k in ("token", "word_norm", "word_raw"):
        v = meta.get(k, None)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def get_list(meta: Dict[str, Any], key: str) -> List[Any]:
    v = meta.get(key, None)
    return v if isinstance(v, list) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards_dir", required=True, help="dir con train_shard_*.pt")
    ap.add_argument("--glob", default="train_shard_*.pt")
    ap.add_argument("--ckpt", required=True, help="checkpoint (.pt) entrenado (best/final)")
    ap.add_argument("--out_csv", required=True, help="ruta del preds.csv a escribir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--topk", type=int, default=5, help="topK clips por item")
    ap.add_argument("--max_items", type=int, default=0, help="0=sin limite; si no, corta para testear")
    ap.add_argument("--print_every", type=int, default=5000)
    args = ap.parse_args()

    shards_dir = Path(args.shards_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    shards = sorted(glob.glob(str(shards_dir / args.glob)))
    if not shards:
        raise RuntimeError(f"No encuentro shards en: {shards_dir} con glob={args.glob}")

    print(f"[DEV] device={args.device}")
    print(f"[SHARDS] {len(shards)} from {shards_dir}")
    print(f"[CKPT] {args.ckpt}")
    print(f"[OUT]  {out_csv}")
    print(f"[MODE] TOPK={args.topk}")

    # Load model
    state = load_state_dict_flex(args.ckpt)
    model = MILAlign(768).to(args.device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[CKPT] loaded. missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"[CKPT] missing (sample): {missing[:10]}")
    if unexpected:
        print(f"[CKPT] unexpected (sample): {unexpected[:10]}")
    model.eval()

    f = open(out_csv, "w", newline="", encoding="utf-8")
    w = csv.writer(f)

    # CSV columns
    w.writerow([
        # word identity
        "token",
        "video_id", "yt_id",
        "seg_id", "segment_key",
        "word_idx", "char_start", "char_end",
        # segment timing (abs)
        "seg_start_abs", "seg_end_abs", "seg_len",
        # prediction
        "rank", "score",
        "pred_clip_key",
        "pred_rel_s", "pred_rel_e",
        "pred_abs_s", "pred_abs_e",
        # flags
        "is_stopword", "is_name", "name_source",
    ])

    written = 0
    items_seen = 0
    bad = 0
    no_sign_fields = 0
    mismatches = 0

    for sp in shards:
        data = torch.load(sp, map_location="cpu")
        if not data:
            continue

        for it in data:
            items_seen += 1
            if args.max_items and items_seen > args.max_items:
                break

            meta = it.get("meta") or {}
            token = safe_token(meta)
            if not token:
                bad += 1
                continue

            text = it.get("text", None)
            video = it.get("video", None)
            if not torch.is_tensor(text) or not torch.is_tensor(video) or video.ndim != 2:
                bad += 1
                continue

            K = int(video.shape[0])
            if K <= 0:
                bad += 1
                continue

            sign_keys = get_list(meta, "sign_keys")
            sign_times_rel = get_list(meta, "sign_times_rel")

            if not sign_keys or not sign_times_rel:
                no_sign_fields += 1
                # Aun así podríamos exportar por índice, pero para tu caso NO conviene.
                continue

            if not (len(sign_keys) == K == len(sign_times_rel)):
                mismatches += 1
                # Para no sacar basura, skip
                continue

            seg_start_abs = safe_float(meta.get("seg_start_abs", meta.get("act_s", meta.get("t0", 0.0))))
            seg_end_abs   = safe_float(meta.get("seg_end_abs",   meta.get("act_e", meta.get("t1", 0.0))))
            seg_len       = safe_float(meta.get("seg_len", max(0.0, seg_end_abs - seg_start_abs)))

            # embed + scores por clip
            with torch.no_grad():
                t = model.forward_text(text.to(args.device))
                v = model.forward_video(video.to(args.device))
                scores = torch.matmul(v, t)  # (K,)

            k = min(args.topk, K)
            topv, topi = torch.topk(scores, k=k)

            # common meta
            video_id = safe_str(meta.get("video_id", ""))
            yt_id = safe_str(meta.get("yt_id", ""))
            seg_id = meta.get("seg_id", None)
            segment_key = safe_str(meta.get("segment_key", ""))
            word_idx = meta.get("word_idx", None)
            char_start = meta.get("char_start", None)
            char_end = meta.get("char_end", None)
            is_stopword = meta.get("is_stopword", None)
            is_name = meta.get("is_name", None)
            name_source = meta.get("name_source", None)

            for r in range(k):
                clip_idx = int(topi[r].detach().cpu().item())
                score = float(topv[r].detach().cpu().item())

                pred_clip_key = safe_str(sign_keys[clip_idx])

                rel_pair = sign_times_rel[clip_idx]
                # rel_pair debe ser (s,e)
                try:
                    rel_s = float(rel_pair[0])
                    rel_e = float(rel_pair[1])
                except Exception:
                    rel_s, rel_e = 0.0, 0.0

                abs_s = seg_start_abs + rel_s
                abs_e = seg_start_abs + rel_e

                w.writerow([
                    token,
                    video_id, yt_id,
                    seg_id, segment_key,
                    word_idx, char_start, char_end,
                    seg_start_abs, seg_end_abs, seg_len,
                    r + 1, score,
                    pred_clip_key,
                    rel_s, rel_e,
                    abs_s, abs_e,
                    is_stopword, is_name, name_source,
                ])
                written += 1

            if items_seen % args.print_every == 0:
                print(f"[PROG] items={items_seen:,} rows={written:,} bad={bad:,} no_sign={no_sign_fields:,} mismatch={mismatches:,}")

        if args.max_items and items_seen > args.max_items:
            break

    f.close()
    print(f"[DONE] items={items_seen:,} rows={written:,} bad={bad:,} no_sign={no_sign_fields:,} mismatch={mismatches:,}")
    print(f"[DONE] {out_csv}")


if __name__ == "__main__":
    main()
