import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from numpy.linalg import norm
from itertools import groupby, count
import warnings
import re
import time

warnings.simplefilter(action="ignore", category=FutureWarning)

try:
    import torch
except Exception:
    torch = None


_UPLOW_RE = re.compile(r"(Upper|Lower)$", re.IGNORECASE)

def strip_upper_lower(s: str) -> str:
    return _UPLOW_RE.sub("", s)

def base_token_from_video_id(video_id: str) -> str:
    token = video_id.split("_", 1)[0]
    return strip_upper_lower(token)

def normalize_words(L_word: list) -> list:
    return [strip_upper_lower(w) for w in L_word]


class Similarity:
    USE_GPU = True
    CHUNK_B = 8192
    TORCH_DTYPE = None

    # NEW: negatives batching
    NEG_BATCH_VIDEOS = 128     # try 64 on 8GB; 128 if stable
    CACHE_NEG_CPU = True      # cache loaded/normalized negatives on CPU to avoid repeated np.load

    def __init__(
        self,
        L_video_id: list,
        label: str,
        L_word: list,
        feature_path: str = "LSF-video-swin-features/",
        pr: bool = True,
        n_max=100,
        exclude_neg_words: list | None = None,
    ):
        if L_video_id is None:
            self.L_video_id = [re.sub(r"\.npy$", "", feature) for feature in os.listdir(feature_path)]
        else:
            self.L_video_id = L_video_id

        self.label = label
        self.L_word = L_word
        self.feature_path = feature_path
        self.pr = pr
        self.n_max = n_max

        self.L_word_base = set(normalize_words(self.L_word))
        self.exclude_neg_base = set(normalize_words(exclude_neg_words or []))

        self.L_video_id_with_word = self.get_videos_id_with_word()
        self.L_video_id_without_word = self.get_videos_id_without_word()

        self.Video_nb = len(self.L_video_id_with_word)

        # CPU load positives (same as before)
        self.Features = self.set_Features()

        self.use_torch = (torch is not None) and self.USE_GPU and torch.cuda.is_available()
        self.device = "cuda" if self.use_torch else "cpu"

        if self.use_torch:
            if self.TORCH_DTYPE is None:
                self.torch_dtype = torch.float16
            else:
                self.torch_dtype = self.TORCH_DTYPE
            print(f"[GPU] Using torch on {self.device} dtype={self.torch_dtype} | chunk_B={self.CHUNK_B}")
        else:
            self.torch_dtype = None
            print("[GPU] Torch/CUDA not enabled -> using NumPy CPU.")

        # cache for negatives (CPU)
        self._neg_cpu_cache = {}  # idx -> np.ndarray

        print(f"There are {self.Video_nb} videos with the words of the list {self.label}.\n")

    def get_videos_id_with_word(self):
        L = []
        for video_id in self.L_video_id:
            base = base_token_from_video_id(video_id)
            if base in self.L_word_base:
                L.append(video_id)
        return L

    def get_videos_id_without_word(self, L_video_id=None):
        if L_video_id is None:
            L_video_id = self.L_video_id

        L = []
        for video_id in L_video_id:
            base = base_token_from_video_id(video_id)
            if base in self.L_word_base:
                continue
            if base in self.exclude_neg_base:
                continue
            L.append(video_id)
        return L

    def get_feature(self, i: int, list_videos=None):
        if list_videos is None:
            list_videos = self.L_video_id_with_word
        features_path = self.feature_path + list_videos[i] + ".npy"
        features = np.load(features_path)
        features_norm = norm(features, axis=1).reshape(features.shape[0], 1)
        features_norm[features_norm == 0] = 1.0
        return features / features_norm

    def set_Features(self):
        Features = []
        for k in range(self.Video_nb):
            Features.append(self.get_feature(k))
        return Features

    def sim_mat(self, i: int, j: int, viz=False):
        sim_mat = self.Features[i] @ self.Features[j].T
        if viz is True:
            fig = plt.figure(figsize=(16, 14))
            sns.heatmap(sim_mat)
            plt.ylabel(self.L_video_id_with_word[i], fontsize=10)
            plt.xlabel(self.L_video_id_with_word[j], fontsize=10)
            plt.show()
            os.makedirs("Sim_images/", exist_ok=True)
            fig.savefig(f"Sim_images/{self.label}{i}{j}.png")
        return sim_mat

    # ---------- GPU helpers ----------
    def _to_torch(self, x_np: np.ndarray) -> "torch.Tensor":
        t = torch.from_numpy(x_np)
        if self.device == "cuda":
            return t.to(device="cuda", dtype=self.torch_dtype, non_blocking=True)
        return t.float()

    def _max_row_col(self, A: "torch.Tensor", B: "torch.Tensor"):
        Ta = A.shape[0]
        Tb = B.shape[0]
        chunk = int(self.CHUNK_B)

        maxA = torch.full((Ta,), -1e9, device=A.device, dtype=torch.float32)
        maxB = torch.full((Tb,), -1e9, device=A.device, dtype=torch.float32)

        for start in range(0, Tb, chunk):
            end = min(start + chunk, Tb)
            Bc = B[start:end]
            sim = A @ Bc.T
            sim_f = sim.float()
            maxA = torch.maximum(maxA, sim_f.max(dim=1).values)
            maxB[start:end] = torch.maximum(maxB[start:end], sim_f.max(dim=0).values)
            del sim, sim_f

        return maxA, maxB

    def _max_row_only(self, A: "torch.Tensor", B: "torch.Tensor"):
        Ta = A.shape[0]
        Tb = B.shape[0]
        chunk = int(self.CHUNK_B)

        maxA = torch.full((Ta,), -1e9, device=A.device, dtype=torch.float32)

        for start in range(0, Tb, chunk):
            end = min(start + chunk, Tb)
            Bc = B[start:end]
            sim = A @ Bc.T
            sim_f = sim.float()
            maxA = torch.maximum(maxA, sim_f.max(dim=1).values)
            del sim, sim_f

        return maxA

    def _get_neg_cpu(self, j: int):
        """Load+normalize negative feature, optionally cache on CPU."""
        if self.CACHE_NEG_CPU and j in self._neg_cpu_cache:
            return self._neg_cpu_cache[j]
        arr = self.get_feature(j, self.L_video_id_without_word)
        if self.CACHE_NEG_CPU:
            self._neg_cpu_cache[j] = arr
        return arr

    def _build_B_all(self, neg_indices):
        """
        Build one big [sum_T, D] torch tensor on GPU for a batch of negatives.
        """
        # concatenate on CPU first (fast), then one transfer
        cpu_list = [self._get_neg_cpu(j) for j in neg_indices]
        B_cpu = np.concatenate(cpu_list, axis=0)  # [sum_T, D]
        return self._to_torch(B_cpu)

    def collect_L(self, sim_threshold=0.6, Negative_ex=False):
        # sample positives
        if self.Video_nb > self.n_max:
            random.seed(42)
            L_positive_videos_idx = random.sample(list(range(0, self.Video_nb)), self.n_max)
            self.L_positive_video_id = [self.L_video_id_with_word[k] for k in L_positive_videos_idx]
        else:
            L_positive_videos_idx = list(range(0, self.Video_nb))
            self.L_positive_video_id = [self.L_video_id_with_word[k] for k in L_positive_videos_idx]

        d_L = {}
        d_Lplus = {}
        d_Lmoins = {}

        for r, k in enumerate(L_positive_videos_idx):
            vid = self.L_positive_video_id[r]
            d_Lplus[vid] = np.zeros(self.Features[k].shape[0], dtype=np.float32)
            d_Lmoins[vid] = np.zeros(self.Features[k].shape[0], dtype=np.float32)

        # preload positives to GPU
        pos_torch = {}
        if self.use_torch:
            with torch.no_grad():
                for k in L_positive_videos_idx:
                    pos_torch[k] = self._to_torch(self.Features[k])

        # -------- L+ --------
        if self.use_torch:
            with torch.no_grad():
                for r, i in enumerate(L_positive_videos_idx[:-1]):
                    Ai = pos_torch[i]
                    for j in L_positive_videos_idx[r + 1:]:
                        Bj = pos_torch[j]
                        max1_t, max2_t = self._max_row_col(Ai, Bj)
                        d_Lplus[self.L_video_id_with_word[i]] += (max1_t >= sim_threshold).float().cpu().numpy()
                        d_Lplus[self.L_video_id_with_word[j]] += (max2_t >= sim_threshold).float().cpu().numpy()
        else:
            for r, i in enumerate(L_positive_videos_idx[:-1]):
                for j in L_positive_videos_idx[r + 1:]:
                    sim_mat = self.Features[i] @ self.Features[j].T
                    max1 = np.amax(sim_mat, axis=1)
                    max2 = np.amax(sim_mat, axis=0)
                    d_Lplus[self.L_video_id_with_word[i]] += np.where(max1 < sim_threshold, 0, 1)
                    d_Lplus[self.L_video_id_with_word[j]] += np.where(max2 < sim_threshold, 0, 1)

        denom_pos = max(1, (len(L_positive_videos_idx) - 1))
        for k in range(len(L_positive_videos_idx)):
            vid = self.L_positive_video_id[k]
            d_Lplus[vid] = d_Lplus[vid] / denom_pos

        # -------- L- --------
        if Negative_ex is True:
            n_moins = 3 * len(L_positive_videos_idx)
            random.seed(42)
            if n_moins < len(self.L_video_id_without_word):
                L_negative_videos_idx = random.sample(list(range(0, len(self.L_video_id_without_word))), n_moins)
            else:
                L_negative_videos_idx = list(range(0, len(self.L_video_id_without_word)))

            print("nb of negative exs :", len(L_negative_videos_idx))

            if self.use_torch:
                with torch.no_grad():
                    # process negatives in batches of videos
                    BATCH = int(self.NEG_BATCH_VIDEOS)

                    for i in L_positive_videos_idx:
                        vid = self.L_video_id_with_word[i]
                        Ai = pos_torch[i]

                        for start in range(0, len(L_negative_videos_idx), BATCH):
                            neg_batch = L_negative_videos_idx[start:start + BATCH]

                            Bj_all = self._build_B_all(neg_batch)  # one big [sum_T, D] on GPU
                            max1_t = self._max_row_only(Ai, Bj_all)
                            d_Lmoins[vid] += (max1_t >= sim_threshold).float().cpu().numpy()

                            del Bj_all
            else:
                for i in L_positive_videos_idx:
                    vid = self.L_video_id_with_word[i]
                    for j in L_negative_videos_idx:
                        sim_mat = self.Features[i] @ self.get_feature(j, self.L_video_id_without_word).T
                        max1 = np.amax(sim_mat, axis=1)
                        d_Lmoins[vid] += np.where(max1 < sim_threshold, 0, 1)

            denom_neg = max(1, (len(L_negative_videos_idx) - 1))
            for k in L_positive_videos_idx:
                vid = self.L_video_id_with_word[k]
                d_Lmoins[vid] = d_Lmoins[vid] / denom_neg

        for k in L_positive_videos_idx:
            vid = self.L_video_id_with_word[k]
            d_L[vid] = d_Lplus[vid] - d_Lmoins[vid]

        if self.use_torch:
            torch.cuda.empty_cache()

        return d_L, d_Lplus, d_Lmoins

    def track_frames(self, L, L_threshold=0.1, seq_threshold=3):
        idx = np.where(L > L_threshold)[0]
        L_frames = []
        L_tmp = list(idx)
        L_tmp.sort()
        c = count()
        try:
            while len(L_tmp) >= seq_threshold:
                L1 = max((list(g) for _, g in groupby(L_tmp, lambda x: x - next(c))), key=len)
                if len(L1) >= seq_threshold:
                    L_frames.append(L1)
                L_tmp = list(set(L_tmp) - set(L1))
                L_tmp.sort()
        except Exception:
            print("no success")
        return L_frames
