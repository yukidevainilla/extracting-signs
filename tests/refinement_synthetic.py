"""Create a tiny synthetic dataset in the layout expected by mine_signs.py.

Each word has a few clips. Every clip of word w contains the same 6-step
"sign" pattern (plus noise) at a random position; everything else is noise.
Videos have T + 15 frames (16-frame window, stride 1) and each frame shows its
own index, so tests can check which frames were cut.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make(root: Path, words=("chat", "chien", "maison"), n_clips=6, D=64, seed=0):
    rng = np.random.default_rng(seed)
    truth = {}
    patterns = {w: rng.normal(size=(6, D)) for w in words}
    for w in words:
        (root / "embeddings" / w).mkdir(parents=True, exist_ok=True)
        (root / "videos" / w).mkdir(parents=True, exist_ok=True)
        for c in range(n_clips):
            T = int(rng.integers(14, 30))
            x = rng.normal(size=(T, D))
            s = int(rng.integers(0, T - 6))
            x[s:s + 6] = patterns[w] + 0.1 * rng.normal(size=(6, D))
            cid = f"{w}_vid{c:03d}_{c:04d}"
            np.save(root / "embeddings" / w / f"{cid}.npy", x.astype(np.float32))
            truth[cid] = [s, s + 5]
            vw = cv2.VideoWriter(str(root / "videos" / w / f"{cid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 64))
            for fidx in range(T + 15):
                img = np.zeros((64, 64, 3), np.uint8)
                img[(fidx // 8) * 8:(fidx // 8) * 8 + 8, (fidx % 8) * 8:(fidx % 8) * 8 + 8] = 255  # a white square marks the frame index
                vw.write(img)
            vw.release()
    (root / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    make(ap.parse_args().out)
