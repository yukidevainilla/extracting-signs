"""Build the per-word refinement dataset from MIL predictions.

For every prediction row at the chosen rank, the candidate interval is cut from
the source video with 7 frames before and 8 after (so that each 16-frame window
is centred on one frame of the candidate, as in the February 2026 clips) and encoded densely with the
BOBSL Video Swin backbone: a 16-frame window slid with stride 1, so a clip of
N frames yields N - 15 feature rows. Preprocessing follows the February 2026
notebook (Signs_Embeddings.ipynb): presize to short side <= 384 and long side
<= 640, resize to 224 x 224, normalise with mean 0.45 and std 0.225.

Output layout, as read by ``sign_annotation refine``::

    OUT/videos/<word>/<word>_<video_id>_<n>.mp4
    OUT/embeddings/<word>/<word>_<video_id>_<n>.npy
    OUT/clips.csv            # one row per clip: source interval, score, occurrence
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

WINDOW = 16
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def folder_name(token: str) -> str:
    """A word as a folder name valid on Windows, macOS and Linux."""
    name = _UNSAFE.sub("_", token.strip()).rstrip(". ")
    if not name:
        raise ValueError(f"Token cannot be used as a folder name: {token!r}")
    return name


def read_frames(path: Path):
    """RGB uint8 frames. PyAV, as in the February 2026 notebook; OpenCV if PyAV is missing."""
    try:
        import av
        with av.open(str(path)) as container:
            return [f.to_ndarray(format="rgb24") for f in container.decode(container.streams.video[0])]
    except ImportError:
        import cv2
        cap, frames = cv2.VideoCapture(str(path)), []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames


# Preprocessing of the February 2026 dense extractor (Signs_Embeddings.ipynb). It differs from the
# MIL candidate encoder: no centre crop (frames are resized to 224 x 224) and mean/std normalisation.
PRESIZE_SHORT, PRESIZE_LONG = 384, 640
MEAN, STD = 0.45, 0.225


def _presize(x):
    _, _, h, w = x.shape
    scale = 1.0
    if min(h, w) > PRESIZE_SHORT:
        scale = min(scale, PRESIZE_SHORT / min(h, w))
    if max(h, w) > PRESIZE_LONG:
        scale = min(scale, PRESIZE_LONG / max(h, w))
    if scale < 1.0:
        x = torch.nn.functional.interpolate(x.float(), size=(int(h * scale), int(w * scale)),
                                            mode="bilinear", align_corners=False).to(torch.uint8)
    return x


def dense_features(model, frames, device, batch_size=16):
    """(len(frames) - 15, 768) features: one per 16-frame window, stride 1."""
    import torch.nn.functional as F
    if len(frames) < WINDOW:
        return np.empty((0, 768), dtype=np.float32)
    video = _presize(torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2))   # T,C,H,W uint8
    _, c, h, w = video.shape
    windows = video.unfold(0, WINDOW, 1).permute(0, 4, 1, 2, 3)              # N,16,C,H,W
    out = []
    for s in range(0, windows.shape[0], batch_size):
        b = windows[s:s + batch_size].to(device)
        n = b.shape[0]
        x = b.reshape(n * WINDOW, c, h, w).float() / 255.0
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).view(n, WINDOW, 3, 224, 224).permute(0, 2, 1, 3, 4)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=str(device).startswith("cuda")):
            out.append(model(x).float().cpu().numpy())
    feats = np.concatenate(out)
    if feats.shape[1] != 768 or not np.isfinite(feats).all():
        raise ValueError("Invalid visual model output")
    return feats.astype(np.float32)


def build_inputs(args):
    from ..cli import device_for, write_json
    from ..upstream import external, read_config, video_info, visual_model

    config = read_config(args.config)
    video_map = {row["id"]: row["video"] for row in config["videos"]}
    out = Path(args.out)
    if out.exists():
        raise ValueError(f"Output already exists: {out}")
    device = device_for(args.device)
    model = visual_model(config["visual_checkpoint"], device)

    rows = []
    with Path(args.predictions).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["rank"]) != args.rank:
                continue
            if args.min_score is not None and float(row["score"]) < args.min_score:
                continue
            if row["video_id"] not in video_map:
                raise ValueError(f"Prediction video_id {row['video_id']!r} not present in config")
            rows.append(row)
    if not rows:
        raise ValueError("No prediction rows selected")

    (out / "videos").mkdir(parents=True)
    (out / "embeddings").mkdir(parents=True)
    counter = defaultdict(int)
    infos, written = {}, []
    for row in rows:
        vid, word = row["video_id"], folder_name(row["token"])
        info = infos.setdefault(vid, video_info(video_map[vid]))
        a, b = float(row["pred_abs_s"]), float(row["pred_abs_e"])
        if args.core_sec:                      # fixed window around the midpoint (LSM cut_clips.py)
            mid = 0.5 * (a + b)
            a, b = mid - args.core_sec / 2, mid + args.core_sec / 2
        # 7 frames before and 8 after: each 16-frame window is then centred on a frame of the candidate
        start = max(0.0, a - args.margin_sec - args.pad_before_frames / info["fps"])
        end = min(info["duration"], b + args.margin_sec + args.pad_after_frames / info["fps"])
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            raise ValueError(f"Invalid interval for occurrence {row['occurrence_id']}")
        n = counter[(word, vid)]
        counter[(word, vid)] += 1
        clip_id = f"{word}_{vid}_{n:04d}"
        vdir, edir = out / "videos" / word, out / "embeddings" / word
        vdir.mkdir(exist_ok=True)
        edir.mkdir(exist_ok=True)
        mp4 = vdir / f"{clip_id}.mp4"
        external([config.get("ffmpeg", "ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
                  "-ss", start, "-i", video_map[vid], "-t", end - start,
                  "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", mp4],
                 out / "ffmpeg.log", 600)
        frames = read_frames(mp4)
        feats = dense_features(model, frames, device, args.batch_size)
        if feats.shape[0] == 0:
            mp4.unlink()
            continue
        np.save(edir / f"{clip_id}.npy", feats)
        written.append({"clip_id": clip_id, "word": word, "token": row["token"], "video_id": vid,
                        "occurrence_id": row["occurrence_id"], "score": row["score"],
                        "clip_abs_s": start, "clip_abs_e": end, "frames": len(frames),
                        "feature_rows": feats.shape[0]})
    with (out / "clips.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(written[0]) if written else ["clip_id"])
        writer.writeheader()
        writer.writerows(written)
    write_json(out / "manifest.json", {"predictions": str(args.predictions), "rank": args.rank,
                                      "margin_sec": args.margin_sec, "min_score": args.min_score,
                                      "pad_before_frames": args.pad_before_frames,
                                      "pad_after_frames": args.pad_after_frames, "core_sec": args.core_sec,
                                      "window": WINDOW, "stride": 1, "clips": len(written),
                                      "words": len({w["word"] for w in written})})
    print(f"Wrote {len(written)} clips for {len({w['word'] for w in written})} words: {out}")
