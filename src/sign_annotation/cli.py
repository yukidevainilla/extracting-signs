"""Portable entry points. All output locations are explicit and refuse overwrites."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import random
import sys
import unicodedata

import numpy as np
import torch
from .core import DIM, MILAlign, collate, iter_items, load_model, mil_infonce, validate_item
from .artifacts import atomic_output, file_sha256, write_json


def device_for(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu")
    return name


def normalize(token):
    return unicodedata.normalize("NFC", token).strip().lower()


def validate_times(meta, k, margin=0.0):
    keys, times = meta.get("sign_keys"), meta.get("sign_times_rel")
    if not isinstance(keys, list) or not isinstance(times, list) or len(keys) != k or len(times) != k:
        raise ValueError("One sign key and relative interval required per visual candidate")
    if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != k:
        raise ValueError("Candidate keys must be nonempty and unique within the bag")
    start, end = float(meta["seg_start_abs"]), float(meta["seg_end_abs"])
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("Segment must have finite 0 <= start < end")
    for pair in times:
        if len(pair) != 2:
            raise ValueError("Intervals must contain start and end")
        a, b = map(float, pair)
        if not math.isfinite(a) or not math.isfinite(b) or not a < b or a < -margin - 1e-4 or b > end - start + margin + 1e-4 or start + a < 0:
            raise ValueError("Candidate times exceed segment bounds and the explicitly allowed margin")
    return start


def prepare(args):
    """Manifest uses absolute seconds; convert to the historical relative-time schema."""
    manifest = Path(args.manifest).resolve()
    output = Path(args.out)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    pending, count, shard_count, occurrence_ids = [], 0, 0, set()
    output.mkdir(parents=True)
    (output / ".incomplete").touch()
    try:
        with manifest.open(encoding="utf-8-sig") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                for field in ("occurrence_id", "video_id", "token"):
                    if not isinstance(row[field], str) or not row[field].strip():
                        raise ValueError(f"Line {line_number}: {field} must be a nonempty string")
                if row["occurrence_id"] in occurrence_ids:
                    raise ValueError(f"Line {line_number}: duplicate occurrence_id")
                occurrence_ids.add(row["occurrence_id"])
                def array(field):
                    p = manifest.parent / row[field]
                    values = np.load(p, allow_pickle=False)
                    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
                        raise ValueError(f"Line {line_number}: {field} must contain real numbers")
                    return torch.from_numpy(values.copy()).float()
                candidates = row["candidates"]
                meta = {
                    "token": normalize(row["token"]), "raw_word": row.get("raw_word", row["token"]),
                    "video_id": row["video_id"], "yt_id": row["video_id"],
                    "occurrence_id": row["occurrence_id"],
                    "seg_start_abs": float(row["segment_start"]),
                    "seg_end_abs": float(row["segment_end"]),
                    "sign_keys": [c["key"] for c in candidates],
                    "sign_times_rel": [[float(c["start"]) - float(row["segment_start"]),
                                        float(c["end"]) - float(row["segment_start"])] for c in candidates],
                }
                if "lemma" in row:
                    meta["lemma"] = row["lemma"]
                for field in ("word_idx", "char_start", "char_end", "seg_id", "subtitle_text"):
                    if field in row:
                        meta[field] = row[field]
                item = validate_item({"text": array("text_embedding"), "video": array("visual_embeddings"), "meta": meta})
                validate_times(meta, item["video"].shape[0], args.allow_segment_margin)
                pending.append(item)
                count += 1
                if len(pending) >= args.shard_size:
                    torch.save(pending, output / f"train_shard_{shard_count:04d}.pt")
                    pending, shard_count = [], shard_count + 1
        if pending:
            torch.save(pending, output / f"train_shard_{shard_count:04d}.pt")
            shard_count += 1
        if not count:
            raise ValueError("Input manifest contains no occurrences")
        write_json(output / "manifest.json", {"occurrences": count, "shards": shard_count,
                   "input_sha256": file_sha256(manifest), "schema": 1,
                   "shard_sha256": {path.name: file_sha256(path) for path in sorted(output.glob('train_shard_*.pt'))},
                   "allowed_segment_margin": args.allow_segment_margin})
        (output / ".incomplete").unlink()
    except Exception:
        # The .incomplete marker prevents training from using a partial set of shards.
        raise
    print(f"Prepared {count} occurrences in {shard_count} shards: {output}")


def train(args):
    target = Path(args.out)
    if target.exists():
        raise ValueError(f"Output already exists: {target}")
    device = device_for(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = MILAlign().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    target.mkdir(parents=True)
    configuration = {k: v for k, v in vars(args).items() if k != "func"}
    configuration.update({"resolved_device": device, "torch": str(torch.__version__),
                          "architecture": "MILAlign-linear-768", "negatives_per_microbatch": args.batch_size - 1,
                          "accumulated_examples_per_step": args.batch_size * args.grad_accum})
    write_json(target / "config.json", configuration)

    def shuffled_epoch():
        buffer = []
        for item in iter_items(args.shards):
            if item["video"].shape[0] < 2:
                continue
            buffer.append(item)
            if len(buffer) >= args.shuffle_buffer:
                yield buffer.pop(random.randrange(len(buffer)))
        random.shuffle(buffer)
        yield from buffer

    def batches():
        while True:
            batch, produced = [], 0
            for item in shuffled_epoch():
                batch.append(item)
                if len(batch) == args.batch_size:
                    yield batch
                    produced += 1
                    batch = []
            if not produced:
                raise ValueError("Not enough valid bags (each needs >=2 clips) for one full batch")

    stream = batches()
    with (target / "train_log.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            tau = 0.1 + (0.05 - 0.1) * min(1.0, step / 6000)
            total = 0.0
            for _ in range(args.grad_accum):
                text, video, mask = (x.to(device) for x in collate(next(stream)))
                loss, _ = mil_infonce(model.forward_text(text), model.forward_video(video), mask, 0.07, tau)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss; check embeddings and learning rate")
                (loss / args.grad_accum).backward()
                total += loss.item() / args.grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            row = {"step": step, "loss": total, "tau": tau}
            if not math.isfinite(total):
                raise ValueError("Non-finite loss")
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"step={step} loss={total:.6f} tau={tau:.6f}")
    with atomic_output(target / "final.pt", binary=True) as handle:
        torch.save({"model": model.state_dict(), "meta": {"step": args.steps, "cfg": configuration}}, handle)
    print(f"Saved {target / 'final.pt'}")


def predict(args):
    target = Path(args.out)
    if target.exists():
        raise ValueError(f"Output already exists: {target}")
    device = device_for(args.device)
    model = load_model(args.checkpoint, device)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = ["occurrence_id", "token", "lemma", "video_id", "rank", "score", "clip_idx", "pred_clip_key",
              "pred_rel_s", "pred_rel_e", "pred_abs_s", "pred_abs_e"]
    count = 0
    with atomic_output(target) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in itertools.islice(iter_items(args.shards), args.max_items or None):
            meta = item["meta"]
            start = validate_times(meta, item["video"].shape[0], args.allow_segment_margin)
            with torch.inference_mode():
                scores = model.forward_video(item["video"].to(device)) @ model.forward_text(item["text"].to(device))
            if not torch.isfinite(scores).all():
                raise ValueError("Prediction contains non-finite scores")
            # Stable ranking gives deterministic tie handling; scores are similarities, not probabilities.
            order = torch.argsort(scores, descending=True, stable=True)[:args.topk]
            for rank, index in enumerate(order.tolist(), 1):
                a, b = map(float, meta["sign_times_rel"][index])
                writer.writerow({"occurrence_id": meta.get("occurrence_id", meta.get("word_key", count)),
                                 "token": meta["token"], "lemma": meta.get("lemma", ""),
                                 "video_id": meta.get("yt_id", meta.get("video_id", "")),
                                 "rank": rank, "score": float(scores[index]), "clip_idx": index,
                                 "pred_clip_key": meta["sign_keys"][index],
                                 "pred_rel_s": a, "pred_rel_e": b, "pred_abs_s": start + a, "pred_abs_e": start + b})
            count += 1
        if not count:
            raise ValueError("No occurrences found in the input shards")
    print(f"Predicted {count} occurrences: {target}")


def demo(args):
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    records = []
    for i in range(12):
        t = rng.normal(size=DIM).astype("float32")
        v = rng.normal(size=(3, DIM)).astype("float32")
        v[0] = t
        np.save(root / f"text_{i}.npy", t)
        np.save(root / f"visual_{i}.npy", v)
        records.append({"occurrence_id": f"synthetic-{i}", "token": ["École", "enfants", "vidéo"][i % 3],
                        "video_id": "synthetic", "segment_start": 10.0, "segment_end": 16.0,
                        "text_embedding": f"text_{i}.npy", "visual_embeddings": f"visual_{i}.npy",
                        "candidates": [{"key": f"clip-{j}", "start": 10.0 + j * 2, "end": 12.0 + j * 2} for j in range(3)]})
    (root / "occurrences.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"Created invented embeddings (not a linguistic evaluation): {root}")


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return result


def _refine(argv):
    from .refinement.mine import main as mine_main
    code = mine_main(argv)
    if code:
        raise RuntimeError("Refinement finished with failed words; see mining_log.csv")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["refine"]:
        try:
            _refine(argv[1:])
        except (ValueError, RuntimeError, OSError) as exc:
            sys.exit(f"ERROR: {exc}")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    from .backbone import convert_bobsl
    p = commands.add_parser("convert-bobsl", help="Prepare the cleaned backbone from an authorized local Oxford checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=convert_bobsl)
    from .upstream import doctor, pipeline, export_clips
    p = commands.add_parser("export-clips", help="Cut ranked predictions from source videos for human review")
    p.add_argument("--config", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=positive, default=1)
    p.add_argument("--limit", type=positive)
    p.set_defaults(func=export_clips)
    p = commands.add_parser("doctor", help="Check a raw-video pipeline config and local dependencies")
    p.add_argument("--config", required=True)
    p.set_defaults(func=doctor)
    p = commands.add_parser("pipeline", help="Run videos/subtitles through pose, segmentation, embeddings and MIL annotation")
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=pipeline)
    from .features import build_bags
    p = commands.add_parser("build-bags", help="Join contextual word parts and indexed visual HDF5 embeddings")
    p.add_argument("--word-emb-dir", required=True)
    p.add_argument("--sign-h5", required=True)
    p.add_argument("--h5-index", required=True)
    p.add_argument("--time-reference", choices=["relative", "absolute"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--margin-sec", type=float, default=0.25)
    p.add_argument("--shard-size", type=positive, default=20000)
    p.add_argument("--max-items", type=positive)
    p.add_argument("--drop-stopwords", action="store_true")
    p.add_argument("--drop-names", action="store_true")
    p.set_defaults(func=build_bags)
    p = commands.add_parser("demo", help="Generate invented embedding inputs")
    p.add_argument("--out", required=True)
    p.set_defaults(func=demo)
    p = commands.add_parser("prepare", help="Convert a JSONL manifest plus NPY embeddings into bags")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard-size", type=positive, default=20000)
    p.add_argument("--allow-segment-margin", type=float, default=0.0, help="Explicit permitted candidate overhang in seconds")
    p.set_defaults(func=prepare)
    p = commands.add_parser("train", help="Train the historical MIL-NCE objective")
    p.add_argument("--shards", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=positive, default=15000)
    p.add_argument("--batch-size", type=positive, default=32)
    p.add_argument("--grad-accum", type=positive, default=8)
    p.add_argument("--shuffle-buffer", type=positive, default=4096)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.set_defaults(func=train)
    p = commands.add_parser("predict", help="Score new bags using a strictly compatible checkpoint")
    p.add_argument("--shards", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--topk", type=positive, default=5)
    p.add_argument("--max-items", type=positive)
    p.add_argument("--allow-segment-margin", type=float, default=0.0, help="Explicit permitted candidate overhang in seconds")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.set_defaults(func=predict)
    from .refinement.inputs import build_inputs
    p = commands.add_parser("refine-inputs", help="Cut predicted candidates per word and encode them densely for refinement")
    p.add_argument("--config", required=True, help="the pipeline config (videos, ffmpeg, visual_checkpoint)")
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=positive, default=1)
    p.add_argument("--pad-before-frames", type=int, default=7, help="frames added before the candidate")
    p.add_argument("--pad-after-frames", type=int, default=8, help="frames added after the candidate")
    p.add_argument("--margin-sec", type=float, default=0.0, help="extra seconds on each side")
    p.add_argument("--core-sec", type=float, help="use a fixed window of this length around the candidate midpoint")
    p.add_argument("--min-score", type=float, help="skip predictions below this cosine score")
    p.add_argument("--batch-size", type=positive, default=16)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.set_defaults(func=build_inputs)
    # 'refine' is dispatched before parsing (below) so that all its options pass through unchanged.
    commands.add_parser("refine", add_help=False,
                        help="Mine recurrent sign clips per word (Lascar refinement); see 'refine --help'")
    args = parser.parse_args(argv)
    if hasattr(args, "allow_segment_margin") and (not math.isfinite(args.allow_segment_margin) or args.allow_segment_margin < 0):
        parser.error("Segment margin must be finite and >=0")
    if hasattr(args, "margin_sec") and (not math.isfinite(args.margin_sec) or args.margin_sec < 0):
        parser.error("Margin must be finite and >=0")
    if args.command == "train" and (args.batch_size < 2 or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Training requires batch-size >=2 and finite lr >0")
    try:
        args.func(args)
    except ImportError as exc:
        parser.exit(1, f"Missing optional dependency: {exc}. See environments/README.md.\n")
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
