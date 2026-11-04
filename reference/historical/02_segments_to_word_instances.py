# 02_segments_to_word_instances.py
# Build a word-occurrence table from per-video *.segments.jsonl.
#
# - Offsets are computed on text_norm (as requested).
# - Tokenization is Unicode-friendly and keeps internal apostrophes/hyphens
#   typical for French (e.g., "aujourd'hui", "s'est", "Jean-Luc").
# - No filtering (stopwords/names) yet; we just create the table with placeholders.
#
# Usage:
#   python 02_segments_to_word_instances.py ^
#     --in_root "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\subtitles\segments_jsonl" ^
#     --out_root "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\subtitles\words_jsonl"
#
# Output:
#   words.jsonl
#   manifest_words.json
#   problems_words.jsonl

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

# Token regex:
# - Starts with a Unicode letter/number
# - May contain internal apostrophes or hyphens between alphanum chunks
# Examples captured:
#   aujourd'hui, s'est, Média'Pi, Jean-Luc, l'UNAM (though that's not French-only)
# Also captures numbers like 2021
#
# NOTE: Offsets are from text_norm, so tokenization must be applied to text_norm.
TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+(?:[’'][0-9A-Za-zÀ-ÖØ-öø-ÿ]+)*(?:-[0-9A-Za-zÀ-ÖØ-öø-ÿ]+)*")


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


def iter_jsonl(path: Path) -> Iterator[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"JSON decode error in {path} at line {line_no}: {e}") from e


def tokenize_with_offsets(text_norm: str) -> List[Tuple[str, int, int]]:
    """
    Returns list of (token_raw, start_char, end_char_exclusive) with offsets on text_norm.
    """
    out: List[Tuple[str, int, int]] = []
    for m in TOKEN_RE.finditer(text_norm):
        tok = m.group(0)
        out.append((tok, m.start(), m.end()))
    return out


def normalize_word_for_key(tok: str) -> str:
    """
    Word normalization for keys/stats only (NOT for offsets):
    - lowercase
    - normalize curly apostrophe to straight apostrophe
    """
    tok = tok.replace("’", "'")
    return tok.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", type=str, required=True, help="Folder containing *.segments.jsonl")
    ap.add_argument("--out_root", type=str, required=True, help="Output folder for words.jsonl + manifests")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    ap.add_argument("--max_files", type=int, default=0, help="For debugging: process only first N segment files (0=all)")
    args = ap.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    out_words = out_root / "words.jsonl"
    out_manifest = out_root / "manifest_words.json"
    out_problems = out_root / "problems_words.jsonl"

    if out_words.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing {out_words}. Use --overwrite if intended.")

    seg_files = sorted(in_root.glob("*.segments.jsonl"))

    # Avoid accidentally reading non-segment jsonl
    seg_files = [p for p in seg_files if p.name.endswith(".segments.jsonl")]

    if args.max_files and args.max_files > 0:
        seg_files = seg_files[: args.max_files]

    total_segments = 0
    total_words = 0
    total_empty_text_segments = 0
    total_zero_token_segments = 0
    files_processed = 0

    # Some light stats (optional)
    vocab_counter: Dict[str, int] = {}
    example_tokens: List[str] = []

    with out_words.open("w", encoding="utf-8") as fw, out_problems.open("w", encoding="utf-8") as fp:
        for seg_path in seg_files:
            files_processed += 1
            if files_processed % 50 == 0:
                print(f"[progress] files={files_processed}/{len(seg_files)} segments={total_segments} words={total_words}")

            for seg in iter_jsonl(seg_path):
                total_segments += 1

                video_id = seg.get("video_id")
                seg_id = seg.get("seg_id")
                t0 = seg.get("t0")
                t1 = seg.get("t1")
                text_norm = seg.get("text_norm", "")
                text_raw = seg.get("text_raw", "")
                segment_key = seg.get("segment_key")

                if text_norm is None:
                    text_norm = ""
                if not isinstance(text_norm, str):
                    text_norm = str(text_norm)

                if text_norm.strip() == "":
                    total_empty_text_segments += 1
                    fp.write(json.dumps({
                        "kind": "empty_text_norm",
                        "video_id": video_id,
                        "seg_id": seg_id,
                        "segment_key": segment_key,
                        "t0": t0,
                        "t1": t1,
                        "text_raw_preview": (text_raw[:120] if isinstance(text_raw, str) else ""),
                    }, ensure_ascii=False) + "\n")
                    continue

                toks = tokenize_with_offsets(text_norm)
                if len(toks) == 0:
                    total_zero_token_segments += 1
                    fp.write(json.dumps({
                        "kind": "zero_tokens",
                        "video_id": video_id,
                        "seg_id": seg_id,
                        "segment_key": segment_key,
                        "t0": t0,
                        "t1": t1,
                        "text_norm": text_norm[:200],
                    }, ensure_ascii=False) + "\n")
                    continue

                for word_idx, (tok_raw, c0, c1) in enumerate(toks):
                    word_norm = normalize_word_for_key(tok_raw)

                    # Stable-ish key
                    h = sha1_hex(word_norm)[:8]
                    word_key = f"{segment_key}|w{word_idx}|{h}"

                    rec = {
                        "video_id": video_id,
                        "seg_id": seg_id,
                        "t0": t0,
                        "t1": t1,
                        "segment_key": segment_key,
                        "word_idx": word_idx,
                        "char_start": c0,         # offsets on text_norm
                        "char_end": c1,           # exclusive
                        "word_raw": tok_raw,
                        "word_norm": word_norm,   # for matching / stats
                        # placeholders for later (names list / stopwords / weights)
                        "is_name": False,
                        "name_source": None,
                        "is_stopword": None,
                    }
                    fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    total_words += 1
                    vocab_counter[word_norm] = vocab_counter.get(word_norm, 0) + 1
                    if len(example_tokens) < 30:
                        example_tokens.append(tok_raw)

    manifest = {
        "in_root": str(in_root),
        "out_root": str(out_root),
        "segment_files": len(seg_files),
        "files_processed": files_processed,
        "total_segments_seen": total_segments,
        "total_words_written": total_words,
        "empty_text_norm_segments_skipped": total_empty_text_segments,
        "zero_token_segments_skipped": total_zero_token_segments,
        "token_regex": TOKEN_RE.pattern,
        "example_tokens": example_tokens,
        "top_vocab_preview": sorted(vocab_counter.items(), key=lambda x: x[1], reverse=True)[:50],
        "schema": {
            "video_id": "str",
            "seg_id": "int",
            "t0": "float seconds",
            "t1": "float seconds",
            "segment_key": "str",
            "word_idx": "int (token order within text_norm)",
            "char_start": "int (offset in text_norm)",
            "char_end": "int (exclusive offset in text_norm)",
            "word_raw": "str (as matched in text_norm)",
            "word_norm": "str (lowercase; curly apostrophe normalized)",
            "is_name": "bool placeholder",
            "name_source": "str|null placeholder",
            "is_stopword": "bool|null placeholder",
        }
    }

    with out_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=============================================")
    print("[done]")
    print(f"segment_files:                  {len(seg_files)}")
    print(f"total_segments_seen:            {total_segments}")
    print(f"total_words_written:            {total_words}")
    print(f"empty_text_norm_segments_skip:  {total_empty_text_segments}")
    print(f"zero_token_segments_skip:       {total_zero_token_segments}")
    print(f"words.jsonl:                    {out_words}")
    print(f"manifest_words.json:            {out_manifest}")
    print(f"problems_words.jsonl:           {out_problems}")
    print("=============================================")


if __name__ == "__main__":
    main()
