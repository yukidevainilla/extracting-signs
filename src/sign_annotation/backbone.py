"""Reproduce the cleaned BOBSL backbone from the identified upstream checkpoint."""
from pathlib import Path

import torch

from .artifacts import atomic_output, file_sha256

ORIGINAL_SHA256 = '66cc040141aa4796ffc08bc00e80ee3869011d4af0965a53d8fe67fcac195ee0'


def extract_backbone(payload):
    """Keep visual-encoder tensors, rename their prefix, and omit the generator."""
    if isinstance(payload, list) and payload:
        state = payload[0]
    elif isinstance(payload, dict):
        state = payload.get('state_dict', payload)
    else:
        raise ValueError('Expected a checkpoint dictionary or nonempty list')
    if not isinstance(state, dict):
        raise ValueError('Checkpoint contains no state dictionary')
    result = {}
    for name, value in state.items():
        if name in {'module.generator.weight', 'module.generator.bias'}:
            continue
        prefix = 'module.visual_encoder.'
        if not name.startswith(prefix):
            raise ValueError(f'Unexpected upstream weight: {name}')
        if not isinstance(value, torch.Tensor) or value.is_complex() or not torch.isfinite(value).all():
            raise ValueError(f'Invalid upstream tensor: {name}')
        result['backbone.' + name[len(prefix):]] = value
    if not result:
        raise ValueError('No visual-encoder weights found')
    return {'state_dict': result}


def convert_bobsl(args):
    """Convert a locally supplied, authorized copy without changing its tensor values."""
    source, target = Path(args.checkpoint), Path(args.out)
    if target.exists():
        raise ValueError(f'Output already exists: {target}')
    if file_sha256(source) != ORIGINAL_SHA256:
        raise ValueError('Source checksum differs from the identified Oxford video-swin-s.pth; see docs/BOBSL_PROVENANCE.md')
    payload = extract_backbone(torch.load(source, map_location='cpu', weights_only=True))
    if len(payload['state_dict']) != 351:
        raise ValueError('Expected 351 backbone tensors')
    with atomic_output(target, binary=True) as handle:
        torch.save(payload, handle)
    print(f'Saved {target}: 351 unchanged backbone tensors; SHA-256 {file_sha256(target)}')
