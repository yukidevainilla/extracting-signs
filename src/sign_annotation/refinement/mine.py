"""Mine sign clips for every word in a per-word dataset of interpreted video.

Input layout (one sub-folder per word; file stem = <word>_<video_id>_<segment>):

    DATA_ROOT/
      embeddings/<word>/<word>_<video_id>_<seg>.npy   # (T, D) Video-Swin features, 16-frame window, stride 1
      videos/<word>/<word>_<video_id>_<seg>.mp4       # the window of video the features were computed on

Output (one sub-folder per word):

    OUT_DIR/<word>/<clip_id>_<k>.mp4   # k-th mined sign candidate in that clip
    OUT_DIR/<word>/<word>.csv          # clip id, frame span, mean score
    OUT_DIR/<word>/scores.pkl          # L, L+ and L- per positive clip
    OUT_DIR/mining_log.csv             # one row per word (status, counts, timings)
    OUT_DIR/run_config.json            # all parameters of the run

Defaults reproduce the February 2026 run at LISN (see docs/REFINEMENT.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .similarity import RecurrenceScorer, track_frames
from .video import DEFAULT_FRAME_OFFSET, cut_clip

LOG_FIELDS = [
    "word", "members", "instances_total", "n_max_used", "positives_found",
    "negatives_used", "clips_written", "t_score_s", "t_cut_s", "t_total_s", "status", "error",
]


# ---------------------------------------------------------------------------
# dataset indexing
# ---------------------------------------------------------------------------
def index_embeddings(emb_dir: Path) -> Dict[str, Dict[str, Path]]:
    """word -> {clip_id: npy path}, sorted for reproducibility."""
    out: Dict[str, Dict[str, Path]] = {}
    for wdir in sorted(p for p in emb_dir.iterdir() if p.is_dir()):
        files = sorted(wdir.glob("*.npy"))
        if files:
            out[wdir.name] = {f.stem: f for f in files}
    return out


def _variants(name: str) -> List[str]:
    """Apostrophe/underscore spellings that occur in folder and file names."""
    c = [name, name.replace("_", "'"), name.replace("_", "’"), name.replace("'", "_"),
         name.replace("’", "_"), name.replace("’", "'"), name.replace("'", "’")]
    return list(dict.fromkeys(c))


def resolve_video(vid_dir: Path, word: str, clip_id: str) -> Optional[Path]:
    for wv in _variants(word):
        d = vid_dir / wv
        if not d.is_dir():
            continue
        cands = [clip_id] + _variants(clip_id)
        if clip_id.startswith(word + "_"):
            cands.append(wv + clip_id[len(word):])
        for stem in dict.fromkeys(cands):
            p = d / f"{stem}.mp4"
            if p.exists():
                return p
    return None


# ---------------------------------------------------------------------------
def append_log(path: Path, row: dict):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sign_annotation refine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, help="folder containing embeddings/ and videos/")
    ap.add_argument("--embeddings-dir", type=Path, help="override DATA_ROOT/embeddings")
    ap.add_argument("--videos-dir", type=Path, help="override DATA_ROOT/videos")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--words", nargs="*", help="only these words (default: all)")
    ap.add_argument("--min-instances", type=int, default=2, help="skip words with fewer clips")

    g = ap.add_argument_group("mining parameters (defaults = Feb 2026 run)")
    g.add_argument("--sim-threshold", type=float, default=0.6, help="cosine threshold for a time step to 'match' a clip")
    g.add_argument("--l-threshold", type=float, default=0.2, help="keep time steps with L > this")
    g.add_argument("--seq-threshold", type=int, default=4, help="minimum run length (feature steps)")
    g.add_argument("--n-max", type=int, default=1000, help="max positive clips per word")

    g = ap.add_argument_group("negatives")
    g.add_argument("--negatives", choices=["none", "other-words"], default="none",
                   help="'none' reproduces Feb 2026 (no negatives were reachable from the per-word folders); "
                        "'other-words' samples clips of other words as negatives")
    g.add_argument("--neg-ratio", type=int, default=3, help="negatives per positive")

    g = ap.add_argument_group("clip cutting")
    g.add_argument("--frame-offset", type=int, default=DEFAULT_FRAME_OFFSET)
    g.add_argument("--pad", type=int, default=0, help="extra frames on each side of a mined clip")
    g.add_argument("--no-video", action="store_true", help="only write scores and CSVs")

    ap.add_argument("--cpu", action="store_true", help="do not use CUDA")
    ap.add_argument("--overwrite", action="store_true", help="re-mine words that already have output")
    a = ap.parse_args(argv)
    if a.embeddings_dir is None:
        if a.data_root is None:
            ap.error("give --data-root or --embeddings-dir")
        a.embeddings_dir = a.data_root / "embeddings"
    if a.videos_dir is None and a.data_root is not None:
        a.videos_dir = a.data_root / "videos"
    if a.videos_dir is None and not a.no_video:
        ap.error("give --data-root or --videos-dir (or --no-video)")
    return a


def main(argv=None):
    a = parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "run_config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    log_path = a.out_dir / "mining_log.csv"

    index = index_embeddings(a.embeddings_dir)
    counts = {w: len(v) for w, v in index.items()}
    print(f"[INFO] {len(index)} word folders, {sum(counts.values())} clips in {a.embeddings_dir}")

    groups = {w: [w] for w in sorted(index)}
    if a.words:
        groups = {k: v for k, v in groups.items() if k in set(a.words)}

    # global list of all clips, for negatives
    all_clips: List[Tuple[str, str, Path]] = [(w, cid, p) for w in sorted(index) for cid, p in index[w].items()]

    todo = []
    for label, members in groups.items():
        n = sum(counts[m] for m in members)
        if n < a.min_instances:
            continue
        if not a.overwrite and (a.out_dir / label / f"{label}.csv").exists():
            continue
        todo.append((label, members, n))
    todo.sort(key=lambda x: (x[2], x[0].lower()))  # few instances first, as in Feb 2026
    print(f"[INFO] {len(todo)} labels to mine")

    t_all = time.perf_counter()
    n_ok = n_fail = 0
    for k, (label, members, n) in enumerate(todo, 1):
        t0 = time.perf_counter()
        row = {"word": label, "members": "|".join(members), "instances_total": n,
               "n_max_used": min(a.n_max, n)}
        print(f"\n[{k}/{len(todo)}] {label}  members={members}  clips={n}")
        try:
            positives = {}
            for m in members:
                positives.update(index[m])
            negatives = None
            if a.negatives == "other-words":
                negatives = {f"{w}/{cid}": p for w, cid, p in all_clips if w not in members}

            scorer = RecurrenceScorer(positives, negatives, n_max=a.n_max, neg_ratio=a.neg_ratio,
                                      use_gpu=not a.cpu, verbose=True)
            row["positives_found"] = scorer.n_positives
            if scorer.n_positives <= 1:
                row.update(status="skip_not_enough_positives", t_total_s=round(time.perf_counter() - t0, 4))
                append_log(log_path, row)
                continue

            ts = time.perf_counter()
            res = scorer.score(sim_threshold=a.sim_threshold, use_negatives=negatives is not None)
            row["t_score_s"] = round(time.perf_counter() - ts, 4)
            row["negatives_used"] = res.n_negatives

            wdir = a.out_dir / label
            wdir.mkdir(parents=True, exist_ok=True)
            results, t_cut = [], 0.0
            for cid in res.positive_ids:
                runs = track_frames(res.L[cid], l_threshold=a.l_threshold, seq_threshold=a.seq_threshold)
                if not runs:
                    continue
                src = None
                if not a.no_video:
                    member = next(m for m in members if cid in index[m])
                    src = resolve_video(a.videos_dir, member, cid)
                    if src is None:
                        print(f"    [WARN] no video for {cid}")
                        continue
                for j, fr in enumerate(runs):
                    out_mp4 = wdir / f"{cid}_{j}.mp4"
                    if src is not None and not out_mp4.exists():
                        tc = time.perf_counter()
                        cut_clip(src, out_mp4, fr, frame_offset=a.frame_offset, pad=a.pad)
                        t_cut += time.perf_counter() - tc
                    results.append({
                        "video_ids": f"{cid}_{j}",
                        "frames_nb": len(fr),
                        "start_frame": fr[0],
                        "end_frame": fr[-1],
                        "mid_frame": fr[len(fr) // 2],
                        "mean_L": float(np.mean(res.L[cid][fr])),
                        "mean_L_plus": float(np.mean(res.L_plus[cid][fr])),
                        "source_video": src.name if src else "",
                    })
            with (wdir / "scores.pkl").open("wb") as f:
                pickle.dump({"L": res.L, "L_plus": res.L_plus, "L_minus": res.L_minus}, f)
            cols = ["video_ids", "frames_nb", "start_frame", "end_frame", "mid_frame",
                    "mean_L", "mean_L_plus", "source_video"]
            with (wdir / f"{label}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(results)
            row.update(clips_written=len(results), t_cut_s=round(t_cut, 4), status="ok",
                       t_total_s=round(time.perf_counter() - t0, 4))
            print(f"    [DONE] clips={len(results)}  score={row['t_score_s']}s  cut={t_cut:.2f}s")
            n_ok += 1
        except Exception as e:  # keep going on errors, log them
            n_fail += 1
            traceback.print_exc()
            row.update(status="fail", error=f"{type(e).__name__}: {e}",
                       t_total_s=round(time.perf_counter() - t0, 4))
        append_log(log_path, row)

    print(f"\n[ALL DONE] ok={n_ok} failed={n_fail} in {(time.perf_counter() - t_all) / 60:.1f} min. Log: {log_path}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
