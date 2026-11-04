"""Refinement stage: agreement with the February 2026 code and end-to-end runs on synthetic data."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sign_annotation.refinement import mine  # noqa: E402
from sign_annotation.refinement.similarity import RecurrenceScorer, track_frames  # noqa: E402
from refinement_synthetic import make  # noqa: E402

try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


def legacy():
    """The February 2026 Similarity class; needs matplotlib and seaborn."""
    spec = importlib.util.spec_from_file_location("legacy_sim", ROOT / "reference" / "refinement_feb2026" / "similarity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Similarity.USE_GPU = False
    return module


def have_legacy_deps():
    return all(importlib.util.find_spec(m) for m in ("matplotlib", "seaborn"))


class ReferenceAgreementTests(unittest.TestCase):
    @unittest.skipUnless(have_legacy_deps(), "matplotlib/seaborn needed to import the 2026 reference")
    def test_track_frames_matches_reference(self):
        old = legacy()
        rng = np.random.default_rng(1)
        for _ in range(200):
            values = rng.random(40)
            self.assertEqual(old.Similarity.track_frames(None, values, L_threshold=0.5, seq_threshold=3),
                             track_frames(values, l_threshold=0.5, seq_threshold=3))

    @unittest.skipUnless(have_legacy_deps(), "matplotlib/seaborn needed to import the 2026 reference")
    def test_scores_match_reference_cpu_path(self):
        old = legacy()
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as tmp:
            flat = Path(tmp)
            for word, n in [("chat", 7), ("chien", 12)]:
                for c in range(n):
                    np.save(flat / f"{word}_v{c}_{c:04d}.npy",
                            rng.normal(size=(int(rng.integers(5, 20)), 32)).astype(np.float32))
            for negatives in (False, True):
                ref = old.Similarity(None, "chat", ["chat"], feature_path=str(flat) + os.sep, n_max=5)
                d_l, d_plus, d_minus = ref.collect_L(sim_threshold=0.3, Negative_ex=negatives)
                pos = {v: flat / f"{v}.npy" for v in ref.L_video_id_with_word}
                neg = {v: flat / f"{v}.npy" for v in ref.L_video_id_without_word}
                res = RecurrenceScorer(pos, neg, n_max=5, use_gpu=False, verbose=False).score(0.3, use_negatives=negatives)
                self.assertEqual(sorted(res.positive_ids), sorted(d_l))
                for v in d_l:
                    np.testing.assert_allclose(res.L_plus[v], d_plus[v], atol=1e-6)
                    np.testing.assert_allclose(res.L_minus[v], d_minus[v], atol=1e-6)
                    np.testing.assert_allclose(res.L[v], d_l[v], atol=1e-6)


@unittest.skipUnless(HAVE_CV2, "opencv-python needed")
class MiningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.root = Path(cls.tmp) / "data"
        cls.truth = make(cls.root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_finds_planted_sign_with_and_without_negatives(self):
        for negatives in ("none", "other-words"):
            out = Path(self.tmp) / f"out_{negatives}"
            code = mine.main(["--data-root", str(self.root), "--out-dir", str(out), "--cpu",
                              "--negatives", negatives, "--l-threshold", "0.5"])
            self.assertEqual(code, 0)
            hits = total = 0
            for word in ["chat", "chien", "maison"]:
                rows = list(csv.DictReader(open(out / word / f"{word}.csv", encoding="utf-8")))
                self.assertTrue(rows, word)
                for r in rows:
                    s, e = self.truth[r["video_ids"].rsplit("_", 1)[0]]
                    total += 1
                    hits += int(r["start_frame"]) <= e and int(r["end_frame"]) >= s
                    self.assertTrue((out / word / f"{r['video_ids']}.mp4").exists())
            self.assertGreater(hits / total, 0.9, negatives)

    def test_cut_starts_at_window_centre(self):
        from sign_annotation.refinement.video import cut_clip
        src = sorted((self.root / "videos" / "chat").glob("*.mp4"))[0]
        out = Path(self.tmp) / "cut.mp4"
        self.assertEqual(cut_clip(src, out, [3, 4, 5, 6]), 4)
        source = [f.astype(float) for f in _frames(src)]
        first = _frames(out)[0].astype(float)
        self.assertEqual(int(np.argmin([np.abs(f - first).mean() for f in source])), 10)


@unittest.skipUnless(HAVE_CV2 and shutil.which("ffmpeg") and importlib.util.find_spec("torchvision"),
                     "opencv, ffmpeg and torchvision needed")
class InputTests(unittest.TestCase):
    def test_dense_features_one_row_per_window(self):
        import torch
        from sign_annotation.refinement.inputs import dense_features

        class Stub(torch.nn.Module):
            def forward(self, x):  # (B, 3, 16, 224, 224) -> (B, 768)
                self.last_shape = tuple(x.shape)
                return x.mean(dim=(1, 2, 3, 4)).unsqueeze(1).repeat(1, 768)

        stub = Stub()
        frames = [np.full((120, 160, 3), i, np.uint8) for i in range(40)]
        feats = dense_features(stub, frames, "cpu", batch_size=7)
        self.assertEqual(feats.shape, (25, 768))
        self.assertEqual(stub.last_shape[1:], (3, 16, 224, 224))
        # window i averages frames i..i+15, normalised with mean 0.45 and std 0.225
        np.testing.assert_allclose(feats[:, 0], ((np.arange(25) + 7.5) / 255 - 0.45) / 0.225, atol=1e-4)

    def test_folder_names_are_portable(self):
        from sign_annotation.refinement.inputs import folder_name
        self.assertEqual(folder_name("aujourd'hui"), "aujourd'hui")
        self.assertEqual(folder_name("a/b"), "a_b")
        with self.assertRaises(ValueError):
            folder_name("  ")


def _frames(path):
    import cv2
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames


if __name__ == "__main__":
    unittest.main()
