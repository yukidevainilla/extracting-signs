"""Explicit adapter for the recovered CamemBERT-parts / visual-HDF5 workflow."""
from collections import defaultdict
import json
import math
from pathlib import Path

import torch
from .core import validate_item


def video_id(value):
    """Remove a media extension while preserving dots inside a video identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Video IDs must be nonempty strings')
    value = value.strip().lower()
    suffix = Path(value).suffix
    if suffix in {'.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4v', '.mpeg', '.mpg', '.wmv'}:
        value = value[:-len(suffix)]
    return value


def build_bags(args):
    """Join word occurrences to visual candidates by video and subtitle interval."""
    try:
        import h5py
    except ImportError as exc:
        raise ValueError("build-bags needs h5py; install sign-annotation[hdf5]") from exc
    from .cli import normalize, validate_times, write_json
    output = Path(args.out)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    parts = sorted(Path(args.word_emb_dir).glob("word_emb_part_*.pt"))
    if not parts:
        raise ValueError("No word_emb_part_*.pt files")
    index = defaultdict(list)
    index_keys = set()
    with Path(args.h5_index).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            a, b = float(row['s']), float(row['e'])
            if not math.isfinite(a) or not math.isfinite(b) or a >= b:
                raise ValueError('HDF5 index contains an invalid candidate interval')
            group = (video_id(row['vid']), int(row['seg_id']))
            key = row['k']
            if not isinstance(key, str) or not key or (group, key) in index_keys:
                raise ValueError('HDF5 candidate keys must be nonempty and unique within a segment')
            index_keys.add((group, key))
            index[group].append(row)
    for rows in index.values():
        rows.sort(key=lambda x: (float(x["s"]), x["k"]))
    output.mkdir(parents=True)
    (output / ".incomplete").touch()
    pending, written, filtered, unmatched, shard, max_overhang = [], 0, 0, 0, 0, 0.0
    occurrence_ids = set()

    def flush():
        nonlocal shard, pending
        if pending:
            torch.save(pending, output / f"train_shard_{shard:04d}.pt")
            shard += 1
            pending = []

    with h5py.File(args.sign_h5, "r") as visual:
        for part in parts:
            payload = torch.load(part, map_location="cpu", weights_only=True, mmap=True)
            if payload["emb"].shape[0] != len(payload["meta"]):
                raise ValueError(f"Text/meta count mismatch in {part.name}")
            for emb, original_meta in zip(payload["emb"], payload["meta"]):
                for requested, field in ((args.drop_stopwords, "is_stopword"), (args.drop_names, "is_name")):
                    if requested and field not in original_meta:
                        raise ValueError(f"Requested filter requires metadata field {field}; run metadata enrichment first")
                if (args.drop_stopwords and original_meta.get("is_stopword")) or (args.drop_names and original_meta.get("is_name")):
                    filtered += 1
                    continue
                fields = str(original_meta.get("segment_key", "")).split("|")
                if len(fields) < 4:
                    raise ValueError("segment_key must encode video|segment_id|start_ms|end_ms|...")
                vid = video_id(original_meta["video_id"])
                sid, start, end = int(fields[1]), int(fields[2]) / 1000, int(fields[3]) / 1000
                if end <= start or start < 0:
                    raise ValueError("Invalid subtitle interval in segment_key")
                selected = []
                for candidate in index.get((vid, sid), []):
                    a, b = float(candidate["s"]), float(candidate["e"])
                    if args.time_reference == "absolute":
                        a, b = a - start, b - start
                    if b >= -args.margin_sec and a <= end - start + args.margin_sec:
                        selected.append((candidate["k"], a, b))
                if not selected:
                    unmatched += 1
                    continue
                vectors = torch.stack([torch.from_numpy(visual[key][...]) for key, _, _ in selected])
                meta = dict(original_meta)
                token = str(meta.get("word_norm", meta.get("word_raw", "")))
                meta.update({"token": normalize(token), "yt_id": vid, "seg_id": sid,
                             "seg_start_abs": start, "seg_end_abs": end,
                             "sign_keys": [key for key, _, _ in selected],
                             "sign_times_rel": [[a, b] for _, a, b in selected],
                             "occurrence_id": meta['word_key'] if 'word_key' in meta else f"{meta['segment_key']}|w{meta['word_idx']}"})
                if meta['occurrence_id'] in occurrence_ids:
                    raise ValueError('Duplicate word occurrence across embedding parts')
                occurrence_ids.add(meta['occurrence_id'])
                item = validate_item({"text": emb.clone(), "video": vectors, "meta": meta})
                item['text'], item['video'] = item['text'].float(), item['video'].float()
                validate_item(item)
                # Selection margin is an overlap criterion, not a bound on clip length.
                # Record the actual overhang, so prediction must opt into it explicitly.
                overhang = max(max(0.0, -a, b - (end - start)) for _, a, b in selected)
                validate_times(meta, len(selected), overhang + 1e-4)
                max_overhang = max(max_overhang, overhang)
                pending.append(item)
                written += 1
                if len(pending) >= args.shard_size:
                    flush()
                if args.max_items and written >= args.max_items:
                    break
            if args.max_items and written >= args.max_items:
                break
    flush()
    if not written:
        raise ValueError("No matched occurrences; check IDs, segment keys and explicit time reference")
    write_json(output / "manifest.json", {"occurrences": written, "filtered": filtered, "unmatched": unmatched,
               "shards": shard, "h5_time_reference": args.time_reference,
               "selection_overlap_margin_seconds": args.margin_sec,
               "max_candidate_overhang_seconds": max_overhang,
               "drop_stopwords": args.drop_stopwords, "drop_names": args.drop_names})
    (output / ".incomplete").unlink()
    print(f"Built {written} bags; filtered={filtered}, unmatched={unmatched}, max overhang={max_overhang:.6f}s -> {output}")
