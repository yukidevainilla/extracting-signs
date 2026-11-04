# 03_word_embeddings_camembert.py
# Build contextual word embeddings (CamemBERT-base) for every word occurrence in words.jsonl,
# using offsets computed on text_norm.
#
# INPUTS:
#   - segments_jsonl/*.segments.jsonl  (from 01_vtt_to_segments_jsonl.py)
#   - words_jsonl/words.jsonl          (from 02_segments_to_word_instances.py)
#
# OUTPUTS:
#   - out_root/word_emb_part_000.pt, word_emb_part_001.pt, ...
#       Each shard: {"emb": FloatTensor [N,768], "meta": list[dict]}
#   - out_root/word_emb_index.jsonl
#       One line per word occurrence: maps word_key -> (part, offset_in_part)
#   - out_root/manifest_word_emb.json
#   - out_root/problems_word_emb.jsonl
#
# Key properties:
#   - Offsets are matched on text_norm.
#   - Each subtitle segment is encoded ONCE; then we pool subtokens for its words.
#   - Uses "fast" tokenizer offset_mapping. (Requires transformers >= 4.x)
#   - GPU supported. (torch + cuda)
#
# Usage (CMD single line recommended):
#   python "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\03_word_embeddings_camembert.py" ^
#     --segments_root "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\subtitles\segments_jsonl" ^
#     --words_jsonl "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\subtitles\words_jsonl\words.jsonl" ^
#     --out_root "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\subtitles\word_emb_camembert_base" ^
#     --model_name "camembert-base" ^
#     --device "cuda" ^
#     --shard_size 200000
#
# Notes:
# - If you get an error about "offset_mapping" not supported, you are not using a *fast* tokenizer.
#   Ensure transformers is installed and the tokenizer is fast by default for CamemBERT.

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import torch

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError as e:
    raise SystemExit(
        "transformers is not installed in this environment.\n"
        "Install with: pip install transformers\n"
        "Then rerun."
    ) from e


# -----------------------------
# Helpers
# -----------------------------
def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"JSON decode error in {path} at line {line_no}: {e}") from e


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def now_s() -> float:
    return time.time()


# -----------------------------
# Segment lookup
# -----------------------------
def build_segment_lookup(segments_root: Path) -> Dict[Tuple[str, int], dict]:
    """
    Load all *.segments.jsonl and build a dict keyed by (video_id, seg_id) -> segment dict.
    For 135k segments this is reasonable in RAM.
    """
    seg_files = sorted(segments_root.glob("*.segments.jsonl"))
    lookup: Dict[Tuple[str, int], dict] = {}

    for idx, p in enumerate(seg_files, start=1):
        for seg in iter_jsonl(p):
            video_id = seg.get("video_id")
            seg_id = seg.get("seg_id")
            if video_id is None or seg_id is None:
                continue
            lookup[(video_id, int(seg_id))] = seg
        if idx % 200 == 0:
            print(f"[segments] loaded files={idx}/{len(seg_files)} segments={len(lookup)}")

    print(f"[segments] done. total_segments_loaded={len(lookup)}")
    return lookup


# -----------------------------
# Group words by segment
# -----------------------------
def load_words_grouped(words_jsonl: Path) -> Dict[Tuple[str, int], List[dict]]:
    """
    Load words.jsonl and group word occurrences by (video_id, seg_id).
    Returns dict: (video_id, seg_id) -> list of word records (already include char_start/end on text_norm).
    """
    grouped: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    total = 0
    for w in iter_jsonl(words_jsonl):
        vid = w.get("video_id")
        sid = w.get("seg_id")
        if vid is None or sid is None:
            continue
        grouped[(vid, int(sid))].append(w)
        total += 1
        if total % 250000 == 0:
            print(f"[words] loaded={total:,} unique_segments={len(grouped):,}")
    print(f"[words] done. total_words={total:,} unique_segments={len(grouped):,}")
    return grouped


# -----------------------------
# Offset overlap mapping
# -----------------------------
def subtokens_for_span(offsets: List[Tuple[int, int]], span0: int, span1: int) -> List[int]:
    """
    Given tokenizer offsets for subtokens (on text_norm), return indices of subtokens
    whose char-span overlaps [span0, span1).
    Offsets like (0,0) are special tokens and will be ignored by overlap logic.
    """
    idxs: List[int] = []
    for i, (a, b) in enumerate(offsets):
        # ignore special tokens with (0,0)
        if a == 0 and b == 0:
            continue
        # overlap condition
        if b <= span0:
            continue
        if a >= span1:
            continue
        idxs.append(i)
    return idxs


# -----------------------------
# Sharding writer
# -----------------------------
class ShardWriter:
    def __init__(self, out_root: Path, shard_size: int):
        self.out_root = out_root
        self.shard_size = shard_size
        self.part_idx = 0
        self.buf_emb: List[torch.Tensor] = []
        self.buf_meta: List[dict] = []
        self.total_written = 0

    def _flush(self):
        if not self.buf_meta:
            return
        emb = torch.stack(self.buf_emb, dim=0).contiguous().cpu()
        meta = self.buf_meta

        out_path = self.out_root / f"word_emb_part_{self.part_idx:03d}.pt"
        torch.save({"emb": emb, "meta": meta}, out_path)

        self.total_written += len(meta)
        print(f"[shard] wrote {out_path.name} rows={len(meta):,} total_written={self.total_written:,}")

        self.part_idx += 1
        self.buf_emb.clear()
        self.buf_meta.clear()

    def add(self, emb_vec: torch.Tensor, meta: dict):
        # emb_vec expected [768]
        self.buf_emb.append(emb_vec.detach().cpu())
        self.buf_meta.append(meta)
        if len(self.buf_meta) >= self.shard_size:
            self._flush()

    def close(self):
        self._flush()


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments_root", type=str, required=True)
    ap.add_argument("--words_jsonl", type=str, required=True)
    ap.add_argument("--out_root", type=str, required=True)

    ap.add_argument("--model_name", type=str, default="camembert-base")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch_segments", type=int, default=32, help="Encode this many segments per forward pass.")
    ap.add_argument("--max_length", type=int, default=256, help="Tokenizer truncation length.")
    ap.add_argument("--shard_size", type=int, default=200000, help="Rows per .pt shard.")
    ap.add_argument("--overwrite", action="store_true")

    args = ap.parse_args()

    segments_root = Path(args.segments_root)
    words_jsonl = Path(args.words_jsonl)
    out_root = Path(args.out_root)
    ensure_dir(out_root)

    index_path = out_root / "word_emb_index.jsonl"
    manifest_path = out_root / "manifest_word_emb.json"
    problems_path = out_root / "problems_word_emb.jsonl"

    if (index_path.exists() or manifest_path.exists()) and not args.overwrite:
        raise SystemExit(f"Output seems to exist in {out_root}. Use --overwrite if you want to overwrite.")

    # Load lookups
    seg_lookup = build_segment_lookup(segments_root)
    words_by_seg = load_words_grouped(words_jsonl)

    # Load model/tokenizer
    print(f"[model] loading tokenizer/model: {args.model_name}")
    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModel.from_pretrained(args.model_name)
    model.eval()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.to(device)

    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size != 768:
        print(f"[warn] model hidden_size={hidden_size}. (Expected 768 for camembert-base)")

    # Prepare writers
    writer = ShardWriter(out_root=out_root, shard_size=args.shard_size)

    # Index maps each word occurrence to a (part_idx, offset_in_part)
    # We'll write it streaming: each line includes part + offset
    f_index = index_path.open("w", encoding="utf-8")
    f_prob = problems_path.open("w", encoding="utf-8")

    # Stats
    total_word_rows = 0
    total_segments_used = 0
    missing_segments = 0
    words_no_subtokens = 0
    truncated_segments = 0

    # We'll iterate segments that have word instances
    all_keys = list(words_by_seg.keys())
    print(f"[run] segments_with_words={len(all_keys):,} batch_segments={args.batch_segments} max_length={args.max_length}")

    t_start = now_s()

    # Batch processing by segments
    for b0 in range(0, len(all_keys), args.batch_segments):
        batch_keys = all_keys[b0:b0 + args.batch_segments]

        # Collect texts + word lists
        texts: List[str] = []
        seg_metas: List[dict] = []
        seg_words_lists: List[List[dict]] = []

        for (video_id, seg_id) in batch_keys:
            seg = seg_lookup.get((video_id, seg_id))
            if seg is None:
                missing_segments += 1
                # still log
                f_prob.write(json.dumps({
                    "kind": "missing_segment",
                    "video_id": video_id,
                    "seg_id": seg_id,
                }, ensure_ascii=False) + "\n")
                continue

            text_norm = seg.get("text_norm", "")
            if not isinstance(text_norm, str) or text_norm.strip() == "":
                # should not happen much since we skipped empties earlier, but safe
                f_prob.write(json.dumps({
                    "kind": "empty_text_norm_at_embed_time",
                    "video_id": video_id,
                    "seg_id": seg_id,
                    "segment_key": seg.get("segment_key"),
                }, ensure_ascii=False) + "\n")
                continue

            texts.append(text_norm)
            seg_metas.append(seg)
            seg_words_lists.append(words_by_seg[(video_id, seg_id)])

        if not texts:
            continue

        # Tokenize batch
        enc = tok(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_offsets_mapping=True,
        )

        # HuggingFace returns offsets_mapping on CPU even if tensors moved; keep a CPU copy
        offsets_batch = enc.pop("offset_mapping")  # [B, T, 2] on CPU
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        # Detect truncation (approx): if any text got cut, tokenizer may set overflowing tokens,
        # but easier: compare longest non-pad token count vs max_length.
        if input_ids.shape[1] >= args.max_length:
            truncated_segments += 1  # coarse counter (counts batches, not segments)

        # Move tensors to device
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model(**enc)
            h = out.last_hidden_state  # [B, T, H]

        B, T, H = h.shape
        assert B == len(texts)

        # Process each segment in batch
        for bi in range(B):
            seg = seg_metas[bi]
            words_list = seg_words_lists[bi]

            video_id = seg["video_id"]
            seg_id = int(seg["seg_id"])
            segment_key = seg.get("segment_key")

            # Offsets for this segment: List[(start,end)]
            offsets = [(int(a), int(b)) for a, b in offsets_batch[bi].tolist()]

            # Hidden states for this segment: [T, H] on device
            h_i = h[bi]

            # For each word instance, pool subtokens
            for w in words_list:
                c0 = int(w["char_start"])
                c1 = int(w["char_end"])

                sub_idx = subtokens_for_span(offsets, c0, c1)

                if len(sub_idx) == 0:
                    words_no_subtokens += 1
                    f_prob.write(json.dumps({
                        "kind": "word_no_subtokens",
                        "video_id": video_id,
                        "seg_id": seg_id,
                        "segment_key": segment_key,
                        "word_idx": w.get("word_idx"),
                        "word_raw": w.get("word_raw"),
                        "word_norm": w.get("word_norm"),
                        "span": [c0, c1],
                        "text_norm": seg.get("text_norm", "")[:220],
                    }, ensure_ascii=False) + "\n")
                    continue

                vec = h_i[sub_idx].mean(dim=0)  # [H]
                vec = l2_normalize(vec)

                # Metadata: keep what we need for later join/debug/training
                meta = {
                    "word_key": w.get("word_key", None),  # might not exist in your current words.jsonl
                    "video_id": video_id,
                    "seg_id": seg_id,
                    "t0": seg.get("t0"),
                    "t1": seg.get("t1"),
                    "segment_key": segment_key,
                    "word_idx": w.get("word_idx"),
                    "char_start": c0,
                    "char_end": c1,
                    "word_raw": w.get("word_raw"),
                    "word_norm": w.get("word_norm"),
                    "is_name": w.get("is_name", False),
                    "name_source": w.get("name_source", None),
                    "is_stopword": w.get("is_stopword", None),
                }

                # Add to shard writer
                # Determine part and offset within current part by tracking writer buffer size
                part_idx = writer.part_idx
                offset_in_part = len(writer.buf_meta)

                writer.add(vec, meta)

                # Write index row
                # If word_key isn't present, we create a stable fallback from segment_key + word_idx.
                wk = meta["word_key"]
                if not wk:
                    wk = f"{segment_key}|w{meta['word_idx']}"

                f_index.write(json.dumps({
                    "word_key": wk,
                    "part": part_idx,
                    "offset": offset_in_part,
                }, ensure_ascii=False) + "\n")

                total_word_rows += 1

            total_segments_used += 1

        # Progress
        if (b0 // args.batch_segments) % 50 == 0:
            dt = now_s() - t_start
            wps = total_word_rows / max(dt, 1e-6)
            print(f"[progress] seg_batches={b0//args.batch_segments}/{math.ceil(len(all_keys)/args.batch_segments)} "
                  f"segments_used={total_segments_used:,} words_written={total_word_rows:,} "
                  f"wps={wps:,.1f} missing_seg={missing_segments:,} no_subtokens={words_no_subtokens:,}")

    # Close writers
    writer.close()
    f_index.close()
    f_prob.close()

    dt = now_s() - t_start

    manifest = {
        "segments_root": str(segments_root),
        "words_jsonl": str(words_jsonl),
        "out_root": str(out_root),
        "model_name": args.model_name,
        "device": str(device),
        "batch_segments": args.batch_segments,
        "max_length": args.max_length,
        "shard_size": args.shard_size,
        "total_words_written": total_word_rows,
        "total_segments_used": total_segments_used,
        "missing_segments": missing_segments,
        "words_no_subtokens": words_no_subtokens,
        "truncated_batches_coarse": truncated_segments,
        "elapsed_sec": dt,
        "approx_words_per_sec": total_word_rows / max(dt, 1e-6),
        "shards_written": writer.part_idx,
        "embedding_dim": int(hidden_size) if hidden_size is not None else 768,
        "notes": [
            "Offsets were matched on text_norm.",
            "Embeddings are CamemBERT-base last_hidden_state mean-pooled over subtokens overlapping word span.",
            "L2 normalization applied.",
            "No filtering for names/stopwords yet; placeholders kept in meta.",
        ],
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=============================================")
    print("[done]")
    print(f"total_words_written:   {total_word_rows:,}")
    print(f"total_segments_used:   {total_segments_used:,}")
    print(f"missing_segments:      {missing_segments:,}")
    print(f"words_no_subtokens:    {words_no_subtokens:,}")
    print(f"elapsed_sec:           {dt:,.2f}")
    print(f"approx_words_per_sec:  {manifest['approx_words_per_sec']:,.2f}")
    print(f"shards_written:        {writer.part_idx}")
    print(f"index:                 {index_path}")
    print(f"manifest:              {manifest_path}")
    print(f"problems:              {problems_path}")
    print("=============================================")


if __name__ == "__main__":
    main()
