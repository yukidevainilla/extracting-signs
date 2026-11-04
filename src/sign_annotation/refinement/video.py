"""Cut a run of feature indices out of a word clip and save it as .mp4."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2

# The visual features are computed with a sliding window of 16 frames and a
# stride of 1 (a clip with N frames yields N - 15 feature rows). Feature row i
# therefore covers frames i .. i+15 and is centred on frame i + 7.5. The
# original code skipped 7 frames before cutting, i.e. it maps a feature index
# to the frame at the centre of its window. Keep 7 to reproduce the published
# clips; see README "Known limitations" about boundary precision.
DEFAULT_FRAME_OFFSET = 7


def cut_clip(
    video_path: Path,
    out_path: Path,
    feature_indices: Sequence[int],
    frame_offset: int = DEFAULT_FRAME_OFFSET,
    pad: int = 0,
) -> int:
    """Write frames ``[min+offset-pad, max+offset+pad]`` of ``video_path``.

    Returns the number of frames written. ``pad=0`` reproduces Feb 2026.
    """
    idx = sorted(int(i) for i in feature_indices)
    if not idx:
        raise ValueError("empty index list")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    first = max(0, idx[0] + frame_offset - pad)
    n = (idx[-1] - idx[0] + 1) + 2 * pad
    n = min(n, n_total - first)

    for _ in range(first):
        cap.read()
    frames = []
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise IOError(f"no frames read from {video_path} starting at {first}")

    h, w = frames[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    return len(frames)
