"""File checksums and output files that become visible only after a successful write."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def atomic_output(path, *, overwrite=False, binary=False):
    """Write beside the destination, then publish the completed file."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise ValueError(f'Output already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {'encoding': 'utf-8', 'newline': ''}
    handle = tempfile.NamedTemporaryFile(mode='wb' if binary else 'w', dir=path.parent,
                                         prefix=path.name + '.', suffix='.partial',
                                         delete=False, **options)
    temporary = Path(handle.name)
    try:
        with handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists() and not overwrite:
            raise ValueError(f'Output already exists: {path}')
        if overwrite:
            os.replace(temporary, path)
        elif os.name == 'nt':
            # Windows rename refuses to replace an existing destination.
            os.rename(temporary, path)
        else:
            # Linking on the same filesystem publishes without an overwrite race.
            os.link(temporary, path)
            temporary.unlink()
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path, value):
    with atomic_output(path, overwrite=True) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
