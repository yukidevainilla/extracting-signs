import json
from pathlib import Path
import tempfile
import unittest
import torch

from sign_annotation.upstream import subtitles, eaf_signs, read_config, translate_bobsl


class UpstreamTests(unittest.TestCase):
    def test_srt_and_vtt_preserve_cue_order_and_unicode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srt = root / 'captions.srt'
            srt.write_text('1\n00:00:01,200 --> 00:00:03,400\nLes <i>enfants</i> &amp; l’école.\n\n2\n00:00:04,000 --> 00:00:06,000\nBonjour.\n',encoding='utf-8')
            cues = subtitles(srt)
            self.assertEqual(cues[0]['start'],1.2)
            self.assertEqual(cues[0]['text'],'Les enfants & l’école.')
            self.assertEqual([c['seg_id'] for c in cues],[0,1])
            vtt = root / 'captions.vtt'
            vtt.write_text('WEBVTT\n\n00:01.200 --> 00:03.400 align:start\nBonjour.\n',encoding='utf-8')
            self.assertEqual(subtitles(vtt)[0]['end'],3.4)

    def test_whisperx_json_is_audio_aligned_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'speech.json'
            path.write_text(json.dumps({'segments':[{'start':2,'end':4,'text':'Bonjour'}]}),encoding='utf-8')
            self.assertEqual(subtitles(path)[0]['text'],'Bonjour')

    def test_invalid_subtitle_interval_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.srt'
            path.write_text('1\n00:00:03,000 --> 00:00:01,000\nBonjour\n',encoding='utf-8')
            with self.assertRaises(ValueError):
                subtitles(path)

    def test_eaf_only_uses_sign_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.eaf'
            path.write_text('<ANNOTATION_DOCUMENT><TIME_ORDER><TIME_SLOT TIME_SLOT_ID="a" TIME_VALUE="1200"/><TIME_SLOT TIME_SLOT_ID="b" TIME_VALUE="1800"/></TIME_ORDER><TIER TIER_ID="SIGN"><ANNOTATION><ALIGNABLE_ANNOTATION TIME_SLOT_REF1="a" TIME_SLOT_REF2="b"/></ANNOTATION></TIER><TIER TIER_ID="SENTENCE"/></ANNOTATION_DOCUMENT>',encoding='utf-8')
            self.assertEqual(eaf_signs(path),[(1.2,1.8)])

    def test_unreviewed_timeline_and_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json'
            config={'output_dir':'runs/test','visual_checkpoint':'visual.pth','alignment_checkpoint':'best.pt',
                    'videos':[{'id':'video1','video':'sample.mp4','subtitles':'sample.vtt','timeline_reviewed':False}]}
            path.write_text(json.dumps(config),encoding='utf-8')
            with self.assertRaises(ValueError):
                read_config(path)
            config['videos'][0]['timeline_reviewed']=True
            config['videos'].append(dict(config['videos'][0]))
            path.write_text(json.dumps(config),encoding='utf-8')
            with self.assertRaises(ValueError):
                read_config(path)

    def test_bobsl_mapping_matches_recovered_layout(self):
        source={'backbone.layers.1.blocks.0.mlp.fc1.weight':torch.ones(2,2),
                'backbone.layers.1.downsample.norm.weight':torch.ones(2)}
        result=translate_bobsl(source)
        self.assertEqual(set(result),{'features.2.0.mlp.0.weight','features.3.norm.weight'})


if __name__=='__main__':
    unittest.main()
