"""Regression cases for input handling, output completion and resumed runs."""
import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sign_annotation.cli import main
from sign_annotation.core import MILAlign, load_model, validate_item
from sign_annotation.upstream import (TOKEN_RE, bags_match_manifest, doctor, export_clips,
                                      fingerprint, read_config, restore_segment, segment_assets, subtitles)


def bag():
    return {'text': torch.ones(768), 'video': torch.ones(1, 768),
            'meta': {'token': 'word', 'video_id': 'video', 'occurrence_id': 'word-0',
                     'seg_start_abs': 0.0, 'seg_end_abs': 2.0,
                     'sign_keys': ['candidate'], 'sign_times_rel': [[0.0, 1.0]]}}


def config_file(root):
    path = root / 'config.json'
    path.write_text(json.dumps({'output_dir': 'run', 'visual_checkpoint': 'visual.pt',
                               'alignment_checkpoint': 'alignment.pt', 'pose_python': 'python',
                               'videos': [{'id': 'video', 'video': 'video.mp4', 'subtitles': 'words.vtt',
                                           'timeline_reviewed': True}]}), encoding='utf-8')
    return path


class RegressionTests(unittest.TestCase):
    def test_word_extraction_preserves_ligatures_and_combining_accents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'words.srt'
            path.write_text('1\n00:00:00,000 --> 00:00:02,000\nLe cœur de l’e\u0301cole.\n', encoding='utf-8')
            text = subtitles(path)[0]['text']
            self.assertEqual(TOKEN_RE.findall(text), ['Le', 'cœur', 'de', 'l’école'])

    def test_vtt_comments_are_not_subtitle_cues(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'words.vtt'
            path.write_text('WEBVTT\n\nNOTE ignored\n00:00.000 --> 00:01.000\ncomment\n\n'
                            'cue-1\n00:01.000 --> 00:02.000\nBonjour\n', encoding='utf-8')
            cues = subtitles(path)
            self.assertEqual(len(cues), 1)
            self.assertEqual(cues[0]['text'], 'Bonjour')

    def test_malformed_timestamps_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'words.srt'
            for start in ['-00:00:01,000', '00:65:00,000']:
                path.write_text(f'1\n{start} --> 02:00:00,000\nWord\n', encoding='utf-8')
                with self.subTest(start=start), self.assertRaises(ValueError):
                    subtitles(path)

    def test_failed_prediction_does_not_publish_a_partial_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = root / 'bags'
            shards.mkdir()
            bad = bag()
            bad['meta']['sign_times_rel'] = [[3.0, 4.0]]
            torch.save([bag(), bad], shards / 'train_shard_0000.pt')
            torch.save(MILAlign().state_dict(), root / 'model.pt')
            with self.assertRaises(SystemExit):
                main(['predict', '--shards', str(shards), '--checkpoint', str(root / 'model.pt'),
                      '--out', str(root / 'results.csv'), '--device', 'cpu'])
            self.assertFalse((root / 'results.csv').exists())
            self.assertFalse(list(root.glob('*.partial')))

    def test_nonfinite_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = MILAlign().state_dict()
            state['text_proj.weight'][0, 0] = float('nan')
            path = Path(tmp) / 'model.pt'
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, 'NaN'):
                load_model(path)

    def test_complex_embeddings_are_rejected(self):
        item = bag()
        item['text'] = item['text'].to(torch.complex64)
        with self.assertRaisesRegex(ValueError, 'real-valued'):
            validate_item(item)

    def test_dotted_video_ids_do_not_mix_hdf5_candidates(self):
        try:
            import h5py
        except ImportError:
            self.skipTest('h5py optional dependency not installed')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            words = root / 'words'
            words.mkdir()
            metadata, index = [], []
            with h5py.File(root / 'visual.h5', 'w') as handle:
                for i in range(2):
                    vid = f'session.{i + 1:02d}.mp4'
                    metadata.append({'video_id': vid, 'segment_key': f'{vid}|0|0|2000|hash',
                                     'word_idx': 0, 'word_norm': 'word'})
                    index.append({'vid': vid, 'seg_id': 0, 's': 0, 'e': 1, 'k': f'key{i}'})
                    handle.create_dataset(f'key{i}', data=np.full(768, i + 1, dtype='float32'))
            torch.save({'emb': torch.ones(2, 768), 'meta': metadata}, words / 'word_emb_part_0000.pt')
            (root / 'index.jsonl').write_text('\n'.join(json.dumps(x) for x in index), encoding='utf-8')
            main(['build-bags', '--word-emb-dir', str(words), '--sign-h5', str(root / 'visual.h5'),
                  '--h5-index', str(root / 'index.jsonl'), '--time-reference', 'relative', '--out', str(root / 'bags')])
            items = torch.load(root / 'bags/train_shard_0000.pt', weights_only=True)
            self.assertEqual([x['meta']['yt_id'] for x in items], ['session.01', 'session.02'])
            self.assertEqual([x['meta']['sign_keys'] for x in items], [['key0'], ['key1']])

    def test_modified_cached_embeddings_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / 'text.npy', np.ones(768))
            np.save(root / 'visual.npy', np.ones((1, 768)))
            records = [{'text_embedding': 'text.npy', 'visual_embeddings': 'visual.npy'}]
            saved = {'records': records, 'summary': {}, 'assets_sha256': segment_assets(records, root)}
            self.assertEqual(restore_segment(saved, root)[0], records)
            np.save(root / 'text.npy', np.zeros(768))
            with self.assertRaisesRegex(ValueError, 'assets changed'):
                restore_segment(saved, root)

    def test_hdf5_adapter_rejects_complex_values_before_conversion(self):
        try:
            import h5py
        except ImportError:
            self.skipTest('h5py optional dependency not installed')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            words = root / 'words'
            words.mkdir()
            meta = {'video_id': 'video', 'segment_key': 'video|0|0|2000|hash',
                    'word_key': 'word-0', 'word_norm': 'word'}
            (root / 'index.jsonl').write_text(json.dumps(
                {'vid': 'video', 'seg_id': 0, 's': 0, 'e': 1, 'k': 'clip'}), encoding='utf-8')
            for source in ('text', 'visual'):
                text = torch.ones(1, 768, dtype=torch.complex64 if source == 'text' else torch.float32)
                torch.save({'emb': text, 'meta': [meta]}, words / 'word_emb_part_0000.pt')
                with h5py.File(root / 'visual.h5', 'w') as handle:
                    handle.create_dataset('clip', data=np.ones(768, dtype='complex64' if source == 'visual' else 'float32'))
                output = root / source
                with self.subTest(source=source), contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                    main(['build-bags', '--word-emb-dir', str(words), '--sign-h5', str(root / 'visual.h5'),
                          '--h5-index', str(root / 'index.jsonl'), '--time-reference', 'relative', '--out', str(output)])
                self.assertIn('real-valued', errors.getvalue())
                self.assertFalse((output / 'manifest.json').exists())

    def test_bag_reuse_requires_matching_manifest_and_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main(['demo', '--out', str(root / 'demo')])
            manifest = root / 'demo/occurrences.jsonl'
            main(['prepare', '--manifest', str(manifest), '--out', str(root / 'bags')])
            self.assertTrue(bags_match_manifest(root / 'bags', manifest))
            original = manifest.read_bytes()
            manifest.write_bytes(original + b'\n')
            self.assertFalse(bags_match_manifest(root / 'bags', manifest))
            manifest.write_bytes(original)
            with (root / 'bags/train_shard_0000.pt').open('ab') as handle:
                handle.write(b'changed')
            self.assertFalse(bags_match_manifest(root / 'bags', manifest))

    def test_model_hash_detects_same_size_and_timestamp_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = config_file(root)
            for name in ['visual.pt', 'alignment.pt', 'video.mp4', 'words.vtt']:
                (root / name).write_bytes(b'abcd')
            config = read_config(path)
            first = fingerprint(config)
            target = root / 'visual.pt'
            stat = target.stat()
            target.write_bytes(b'efgh')
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertNotEqual(first, fingerprint(config))

    def test_string_boolean_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = config_file(Path(tmp))
            value = json.loads(path.read_text(encoding='utf-8'))
            value['drop_stopwords'] = 'false'
            path.write_text(json.dumps(value), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'JSON boolean'):
                read_config(path)

    def test_doctor_reports_missing_input_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = config_file(root)
            for name in ['visual.pt', 'alignment.pt']:
                (root / name).touch()
            output = io.StringIO()
            with patch('sign_annotation.upstream.importlib.import_module', return_value=SimpleNamespace(__version__='test')), \
                 patch('sign_annotation.upstream.shutil.which', return_value='ffmpeg'), \
                 patch('sign_annotation.upstream.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout='OK', stderr='')), \
                 contextlib.redirect_stdout(output), self.assertRaises(ValueError):
                doctor(SimpleNamespace(config=path))
            report = json.loads(output.getvalue())
            self.assertFalse(report['files']['video:video'])
            self.assertFalse(report['files']['video:subtitles'])

    def test_clip_export_rejects_out_of_range_times_before_cutting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = config_file(root)
            predictions = root / 'predictions.csv'
            predictions.write_text('rank,video_id,pred_abs_s,pred_abs_e\n1,video,10,12\n', encoding='utf-8')
            with patch('sign_annotation.upstream.video_info', return_value={'fps': 25, 'duration': 2}), \
                 patch('sign_annotation.upstream.external') as cut, self.assertRaisesRegex(ValueError, 'outside'):
                export_clips(SimpleNamespace(config=path, predictions=predictions, out=root / 'clips', rank=1, limit=None))
            cut.assert_not_called()


if __name__ == '__main__':
    unittest.main()
