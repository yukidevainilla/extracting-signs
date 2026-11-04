"""Dataset and output checks used before/after mining.

    python -m sign_annotation.refinement.checks duplicates --embeddings-dir DATA/embeddings [--delete]
    python -m sign_annotation.refinement.checks empty-outputs --out-dir OUT [--delete]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def duplicates(emb_dir: Path, delete: bool):
    n_groups = n_removed = 0
    for wdir in sorted(p for p in emb_dir.iterdir() if p.is_dir()):
        groups = defaultdict(list)
        for f in sorted(wdir.glob("*.npy")):
            groups[_md5(f)].append(f)
        for paths in groups.values():
            if len(paths) > 1:
                n_groups += 1
                print(f"[DUP] {wdir.name}: keep {paths[0].name}; duplicates: {[p.name for p in paths[1:]]}")
                if delete:
                    for p in paths[1:]:
                        p.unlink()
                        n_removed += 1
    print(f"duplicate groups: {n_groups}; removed: {n_removed} (delete={delete})")


def empty_outputs(out_dir: Path, delete: bool):
    empty = [p for p in sorted(out_dir.iterdir()) if p.is_dir() and not any(p.glob("*.mp4"))]
    for p in empty:
        print(f"[EMPTY] {p.name}")
        if delete:
            shutil.rmtree(p)
    print(f"word folders without clips: {len(empty)} (delete={delete})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("duplicates")
    a.add_argument("--embeddings-dir", type=Path, required=True)
    a.add_argument("--delete", action="store_true")
    b = sub.add_parser("empty-outputs")
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    if args.cmd == "duplicates":
        duplicates(args.embeddings_dir, args.delete)
    else:
        empty_outputs(args.out_dir, args.delete)


if __name__ == "__main__":
    main()
