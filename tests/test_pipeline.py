import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from sign_annotation.core import MILAlign, collate, load_model, mil_infonce
from sign_annotation.cli import main, validate_times

ROOT = Path(__file__).resolve().parents[1]


class MILTests(unittest.TestCase):
    def test_loss_and_checkpoint_match_historical_implementation(self):
        spec = importlib.util.spec_from_file_location("historical_mil", ROOT / "reference/historical/retrain_wordXsegment_clean_spacy_clipseek_2026-02-02.py")
        old = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name] = old
        spec.loader.exec_module(old)
        torch.manual_seed(7)
        a, b = old.MILAlign(), MILAlign()
        b.load_state_dict(a.state_dict(), strict=True)
        text, video = torch.randn(4, 768), torch.randn(4, 3, 768)
        mask = torch.tensor([[True, True, True], [True, True, False], [True, False, False], [True, True, False]])
        lt, pt = old.mil_infonce(a.forward_text(text), a.forward_video(video), mask, 0.07, 0.1)
        ln, pn = mil_infonce(b.forward_text(text), b.forward_video(video), mask)
        torch.testing.assert_close(lt, ln, rtol=0, atol=0)
        torch.testing.assert_close(pt, pn, rtol=0, atol=0)
        ln.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in b.parameters()))

    def test_padded_candidates_do_not_change_loss(self):
        text = torch.eye(3)
        video = torch.eye(3).unsqueeze(1)
        mask = torch.ones(3, 1, dtype=torch.bool)
        loss, _ = mil_infonce(text, video, mask)
        padded = torch.cat([video, torch.randn(3, 4, 3)], dim=1)
        padded_mask = torch.cat([mask, torch.zeros(3, 4, dtype=torch.bool)], dim=1)
        loss2, _ = mil_infonce(text, padded, padded_mask)
        torch.testing.assert_close(loss, loss2)

    def test_reject_incompatible_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.pt"
            torch.save({"model": {"wrong.weight": torch.zeros(2, 2)}}, p)
            with self.assertRaises(RuntimeError):
                load_model(p)

    def test_reject_bad_timestamps(self):
        meta = {"seg_start_abs": 10, "seg_end_abs": 20, "sign_keys": ["x"], "sign_times_rel": [[11, 12]]}
        with self.assertRaises(ValueError):
            validate_times(meta, 1)

    def test_explicit_margin_preserves_original_boundaries(self):
        meta = {"seg_start_abs": 10, "seg_end_abs": 12, "sign_keys": ["x"], "sign_times_rel": [[1.8, 2.16]]}
        with self.assertRaises(ValueError):
            validate_times(meta, 1)
        self.assertEqual(validate_times(meta, 1, margin=0.2), 10)

    def test_hdf5_adapter_absolute_and_relative(self):
        try:
            import h5py
        except ImportError:
            self.skipTest("h5py optional dependency not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            words = root / 'words'
            words.mkdir()
            meta = {'video_id': 'sample.mp4', 'segment_key': 'sample.mp4|2|10000|14000|hash',
                    'word_idx': 0, 'word_norm': 'École', 'is_stopword': False}
            torch.save({'emb': torch.ones(1, 768), 'meta': [meta]}, words / 'word_emb_part_000.pt')
            with h5py.File(root / 'visual.h5', 'w') as handle:
                handle.create_dataset('key1', data=np.ones(768, dtype='float32'))
                handle.create_dataset('key2', data=np.ones(768, dtype='float32') * 2)
            for reference, offset in [('relative', 0), ('absolute', 10)]:
                index = root / f'{reference}.jsonl'
                index.write_text('\n'.join(json.dumps({'vid':'sample', 'seg_id':2, 'k': f'key{i+1}',
                                                     's': offset + i*2, 'e': offset + (i+1)*2}) for i in range(2)), encoding='utf-8')
                output = root / reference
                main(['build-bags', '--word-emb-dir', str(words), '--sign-h5', str(root / 'visual.h5'),
                      '--h5-index', str(index), '--time-reference', reference, '--out', str(output)])
                bag = torch.load(output / 'train_shard_0000.pt', weights_only=True)[0]
                self.assertEqual(bag['meta']['sign_times_rel'], [[0.0,2.0],[2.0,4.0]])
                self.assertEqual(bag['meta']['token'], 'école')
                self.assertEqual(bag['video'].shape, (2,768))
            with self.assertRaises(SystemExit):
                main(['build-bags', '--word-emb-dir', str(words), '--sign-h5', str(root / 'visual.h5'),
                      '--h5-index', str(index), '--time-reference', reference, '--out', str(root / 'missing_flags'), '--drop-names'])
            self.assertTrue((root / 'missing_flags/.incomplete').exists())

    def test_prepare_train_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo, shards, run = root / "demo", root / "bags", root / "run"
            main(["demo", "--out", str(demo)])
            main(["prepare", "--manifest", str(demo / "occurrences.jsonl"), "--out", str(shards), "--shard-size", "5"])
            main(["train", "--shards", str(shards), "--out", str(run), "--steps", "2", "--batch-size", "4", "--grad-accum", "2", "--device", "cpu"])
            csv_path = root / "preds.csv"
            main(["predict", "--shards", str(shards), "--checkpoint", str(run / "final.pt"), "--out", str(csv_path), "--topk", "2", "--device", "cpu"])
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 24)
            self.assertEqual({r['token'] for r in rows}, {'école', 'enfants', 'vidéo'})
            for row in rows:
                self.assertAlmostEqual(float(row["pred_abs_s"]) - float(row["pred_rel_s"]), 10)
                self.assertLessEqual(float(row["pred_abs_e"]), 16)
            # Running the same export into another path must preserve scores and rankings.
            second = root / "second.csv"
            main(["predict", "--shards", str(shards), "--checkpoint", str(run / "final.pt"), "--out", str(second), "--topk", "2", "--device", "cpu"])
            self.assertEqual(csv_path.read_bytes(), second.read_bytes())
            with self.assertRaises(SystemExit):
                main(["predict", "--shards", str(shards), "--checkpoint", str(run / "final.pt"), "--out", str(csv_path)])

    def test_failed_prepare_has_no_completion_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(["demo", "--out", str(root / "demo")])
            source = root / "demo/occurrences.jsonl"
            records = source.read_text(encoding="utf-8").splitlines()
            bad = json.loads(records[0])
            bad['candidates'][0]['end'] = 300
            source.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(SystemExit):
                main(["prepare", "--manifest", str(source), "--out", str(root / "bad")])
            self.assertFalse((root / "bad/manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
