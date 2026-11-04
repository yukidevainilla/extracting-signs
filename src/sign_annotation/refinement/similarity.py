"""Frame-level recurrence scoring for weakly supervised sign mining.

Given, for one target word,

* a set of *positive* clips (video windows around occurrences of the word), and
* optionally a set of *negative* clips (windows around other words),

each clip is a matrix of L2-normalised visual features, one row per time step.
For every time step ``t`` of every positive clip we compute

    L+(t) = fraction of the other positive clips that contain at least one
            time step with cosine similarity >= ``sim_threshold`` to ``t``
    L-(t) = the same fraction computed over the negative clips
    L(t)  = L+(t) - L-(t)

Time steps that recur across occurrences of the word, and not across
occurrences of other words, get a high ``L``. Runs of consecutive time steps
with ``L > l_threshold`` and length >= ``seq_threshold`` are returned as sign
candidates (:func:`track_frames`).

The arithmetic reproduces the February 2026 implementation
(``legacy/feb2026_scripts/similarity.py``), including the sampling seeds and
the normalisation constants; ``tests/test_refinement.py`` checks this.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import count, groupby
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:  # torch is optional: the NumPy path gives the same result, only slower
    import torch
except Exception:  # pragma: no cover
    torch = None


def load_normalised(path: Path) -> np.ndarray:
    """Load a ``(T, D)`` feature matrix and L2-normalise each row."""
    x = np.load(path)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


@dataclass
class ScoreResult:
    positive_ids: List[str]
    L: Dict[str, np.ndarray]
    L_plus: Dict[str, np.ndarray]
    L_minus: Dict[str, np.ndarray]
    n_negatives: int = 0
    extra: dict = field(default_factory=dict)


class RecurrenceScorer:
    """Compute L+, L- and L for one word.

    Parameters
    ----------
    positives, negatives:
        Mappings ``clip_id -> path to .npy``. Order matters for reproducibility
        (it determines which clips are sampled); pass them sorted.
    n_max:
        Maximum number of positive clips (random sample, seed 42).
    neg_ratio:
        Number of negatives sampled = ``neg_ratio * n_positives`` (seed 42).
    use_gpu:
        Use torch/CUDA in float16 when available.
    """

    CHUNK = 8192

    def __init__(
        self,
        positives: Dict[str, Path],
        negatives: Optional[Dict[str, Path]] = None,
        n_max: int = 1000,
        neg_ratio: int = 3,
        use_gpu: bool = True,
        verbose: bool = True,
    ):
        self.pos_ids = list(positives.keys())
        self.pos_paths = [Path(positives[k]) for k in self.pos_ids]
        self.neg_ids = list((negatives or {}).keys())
        self.neg_paths = [Path(negatives[k]) for k in self.neg_ids] if negatives else []
        self.n_max = n_max
        self.neg_ratio = neg_ratio
        self.verbose = verbose
        self.use_torch = bool(use_gpu and torch is not None and torch.cuda.is_available())
        self._neg_cache: Dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------
    @property
    def n_positives(self) -> int:
        return len(self.pos_ids)

    def _neg(self, j: int) -> np.ndarray:
        if j not in self._neg_cache:
            self._neg_cache[j] = load_normalised(self.neg_paths[j])
        return self._neg_cache[j]

    # ------------------------------------------------------------------
    def score(self, sim_threshold: float = 0.6, use_negatives: bool = True) -> ScoreResult:
        n = self.n_positives
        if n > self.n_max:
            random.seed(42)
            pos_idx = random.sample(list(range(n)), self.n_max)
        else:
            pos_idx = list(range(n))
        ids = [self.pos_ids[k] for k in pos_idx]
        feats = {k: load_normalised(self.pos_paths[k]) for k in pos_idx}

        Lp = {self.pos_ids[k]: np.zeros(feats[k].shape[0], np.float32) for k in pos_idx}
        Lm = {self.pos_ids[k]: np.zeros(feats[k].shape[0], np.float32) for k in pos_idx}

        # ---------------- L+ ----------------
        for r, i in enumerate(pos_idx[:-1]):
            for j in pos_idx[r + 1:]:
                m_i, m_j = self._max_row_col(feats[i], feats[j])
                Lp[self.pos_ids[i]] += (m_i >= sim_threshold)
                Lp[self.pos_ids[j]] += (m_j >= sim_threshold)
        denom = max(1, len(pos_idx) - 1)
        for k in pos_idx:
            Lp[self.pos_ids[k]] = Lp[self.pos_ids[k]] / denom

        # ---------------- L- ----------------
        n_neg_used = 0
        if use_negatives and self.neg_paths:
            n_minus = self.neg_ratio * len(pos_idx)
            random.seed(42)
            if n_minus < len(self.neg_paths):
                neg_idx = random.sample(list(range(len(self.neg_paths))), n_minus)
            else:
                neg_idx = list(range(len(self.neg_paths)))
            n_neg_used = len(neg_idx)
            if self.verbose:
                print(f"    negatives used: {n_neg_used}")
            for i in pos_idx:
                for j in neg_idx:
                    # One count per negative clip, as in the original CPU path.
                    # (The Feb 2026 GPU path took the max over a *batch* of 128
                    # negatives and counted one hit per batch; see README.)
                    m_i = self._max_row_only(feats[i], self._neg(j))
                    Lm[self.pos_ids[i]] += (m_i >= sim_threshold)
            denom_neg = max(1, len(neg_idx) - 1)
            for k in pos_idx:
                Lm[self.pos_ids[k]] = Lm[self.pos_ids[k]] / denom_neg

        L = {self.pos_ids[k]: Lp[self.pos_ids[k]] - Lm[self.pos_ids[k]] for k in pos_idx}
        return ScoreResult(positive_ids=ids, L=L, L_plus=Lp, L_minus=Lm, n_negatives=n_neg_used)

    # ------------------------------------------------------------------
    def _max_row_col(self, A: np.ndarray, B: np.ndarray):
        if self.use_torch:
            with torch.no_grad():
                a = torch.from_numpy(A).cuda().half()
                b = torch.from_numpy(B).cuda().half()
                s = (a @ b.T).float()
                return s.max(dim=1).values.cpu().numpy(), s.max(dim=0).values.cpu().numpy()
        s = A @ B.T
        return s.max(axis=1), s.max(axis=0)

    def _max_row_only(self, A: np.ndarray, B: np.ndarray):
        out = np.full(A.shape[0], -1e9, dtype=np.float32)
        for start in range(0, B.shape[0], self.CHUNK):
            Bc = B[start:start + self.CHUNK]
            if self.use_torch:
                with torch.no_grad():
                    s = (torch.from_numpy(A).cuda().half() @ torch.from_numpy(Bc).cuda().half().T).float()
                    m = s.max(dim=1).values.cpu().numpy()
            else:
                m = (A @ Bc.T).max(axis=1)
            out = np.maximum(out, m)
        return out


def track_frames(L: np.ndarray, l_threshold: float = 0.2, seq_threshold: int = 4) -> List[List[int]]:
    """Return runs of consecutive indices with ``L > l_threshold``.

    Runs are extracted greedily from longest to shortest and only runs of
    length >= ``seq_threshold`` are kept. Identical to the original
    ``Similarity.track_frames``.
    """
    idx = sorted(np.where(L > l_threshold)[0].tolist())
    runs: List[List[int]] = []
    c = count()
    while len(idx) >= seq_threshold:
        longest = max((list(g) for _, g in groupby(idx, lambda x: x - next(c))), key=len)
        if len(longest) >= seq_threshold:
            runs.append(longest)
        idx = sorted(set(idx) - set(longest))
    return runs
