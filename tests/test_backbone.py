from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from sign_annotation.backbone import convert_bobsl, extract_backbone


class BackboneTests(unittest.TestCase):
    def test_conversion_preserves_values_and_removes_generator(self):
        weight = torch.tensor([1.25, -2.0])
        state = {'module.visual_encoder.norm.weight': weight,
                 'module.generator.weight': torch.ones(2), 'module.generator.bias': torch.zeros(2)}
        for source in ({'epoch': 1, 'state_dict': state, 'optimizer': {}}, [state], state):
            with self.subTest(container=type(source).__name__):
                result = extract_backbone(source)['state_dict']
                self.assertEqual(set(result), {'backbone.norm.weight'})
                self.assertTrue(torch.equal(result['backbone.norm.weight'], weight))

    def test_unknown_keys_and_nonfinite_values_are_rejected(self):
        for state in ({'unexpected.weight': torch.ones(2)},
                      {'module.visual_encoder.norm.weight': torch.tensor([float('nan')])}):
            with self.subTest(keys=list(state)), self.assertRaises(ValueError):
                extract_backbone([state])

    def test_unidentified_checkpoint_creates_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / 'input.pt', root / 'output.pt'
            torch.save([{'module.visual_encoder.norm.weight': torch.ones(2)}], source)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                convert_bobsl(SimpleNamespace(checkpoint=source, out=target))
            self.assertFalse(target.exists())
