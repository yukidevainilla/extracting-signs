# 01_vtt_to_segments_jsonl.py
# Turn every .vtt into a clean, uniform JSONL of subtitle segments with:
# - stable IDs (video_id from filename stem, seg_id incremental)
# - timestamps in seconds (float)
# - text_raw (as in VTT cue, lines merged with "\n", no whitespace normalization)
# - text_norm (minimal normalization: collapse whitespace + strip)
# - segment_key (stable-ish join key)
#
# Usage (Windows examples):
#   python 01_vtt_to_segments_jsonl.py ^
#     --in_root "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\subtitles\subtitles" ^
#     --out_root "C:\SIGNARY_PIPELINE\03_WORD_EMBEDDINGS\subtitles\segments_jsonl"
#
# It will also write:
#   manifest.json (global summary)
#   problems.jsonl (files/cues with issues)

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple


# -----------------------------
# Timestamp parsing
# -----------------------------
_TS_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2})[.,](\d{3})\s*$"
)

_CUE_TS_RE = re.compile(
    r"^\s*(\d{2}:\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[.,]\d{3})(?:\s+.*)?$"
)

# Minimal text normalization: whitespace only (no lowercasing, no punctuation edits)
_WS_RE = re.compile(r"\s+")


def ts_to_seconds(ts: str) -> float:
    """
    Convert 'HH:MM:SS.mmm' or 'HH:MM:SS,mmm' to seconds float.
    """
    m = _TS_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Bad timestamp format: {ts!r}")
    hh, mm, ss, ms = map(int, m.groups())
    return hh * 3600 + mm * 60 + ss + (ms / 1000.0)


def normalize_text_minimal(s: str) -> str:
    """
    Only normalize whitespace:
    - collapse any whitespace runs to single space
    - strip ends
    """
    return _WS_RE.sub(" ", s).strip()


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Segment:
    video_id: str
    seg_id: int
    t0: float
    t1: float
    text_raw: str
    text_norm: str
    segment_key: str


@dataclass
class FileSummary:
    video_id: str
    in_path: str
    out_path: str
    segments: int
    empty_text_segments: int
    bad_cues: int


# -----------------------------
# VTT parsing
# -----------------------------
def is_header_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    # Common VTT headers / blocks we ignore
    if s.startswith("WEBVTT"):
        return True
    if s.startswith("Kind:"):
        return True
    if s.startswith("Language:"):
        return True
    if s.startswith("NOTE"):
        return True
    if s.startswith("STYLE"):
        return True
    if s.startswith("REGION"):
        return True
    return False


def looks_like_index_line(line: str) -> bool:
    # Many VTTs have cue index numbers on their own line
    return bool(re.match(r"^\s*\d+\s*$", line))


def parse_vtt_to_segments(text: str, video_id: str) -> Tuple[List[Segment], int]:
    """
    Parse VTT content into Segment objects.
    Returns (segments, bad_cues_count).
    """
    lines = text.splitlines()

    segments: List[Segment] = []
    bad_cues = 0

    i = 0
    seg_id = 0

    while i < len(lines):
        line = lines[i]

        # Skip obvious headers
        if is_header_line(line):
            i += 1
            continue

        # Skip blank lines
        if not line.strip():
            i += 1
            continue

        # Skip cue index line
        if looks_like_index_line(line):
            i += 1
            continue

        # Timestamp line?
        m = _CUE_TS_RE.match(line)
        if not m:
            # Not a cue start; skip this line (robustness for weird files)
            i += 1
            continue

        ts0, ts1 = m.group(1), m.group(2)
        try:
            t0 = ts_to_seconds(ts0)
            t1 = ts_to_seconds(ts1)
        except Exception:
            bad_cues += 1
            i += 1
            continue

        # Collect all following non-empty lines as cue text until blank line
        i += 1
        cue_lines: List[str] = []
        while i < len(lines) and lines[i].strip() != "":
            # Some VTTs include inline metadata lines; keep them as raw text if present
            cue_lines.append(lines[i])
            i += 1

        # Merge lines for raw: preserve exact spacing inside each original line
        text_raw = "\n".join(cue_lines).strip("\n")
        # Norm: minimal whitespace normalization over the merged text
        text_norm = normalize_text_minimal(text_raw)

        # Build a stable-ish segment key (use normalized text hash + rounded timestamps)
        # Using milliseconds-rounded times helps stability across float formatting.
        t0_ms = int(round(t0 * 1000))
        t1_ms = int(round(t1 * 1000))
        h = sha1_hex(text_norm)[:10]
        segment_key = f"{video_id}|{seg_id}|{t0_ms}|{t1_ms}|{h}"

        segments.append(
            Segment(
                video_id=video_id,
                seg_id=seg_id,
                t0=float(f"{t0:.3f}"),
                t1=float(f"{t1:.3f}"),
                text_raw=text_raw,
                text_norm=text_norm,
                segment_key=segment_key,
            )
        )
        seg_id += 1

        # Move past the blank separator (if present)
        i += 1

    return segments, bad_cues


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in_root",
        type=str,
        required=True,
        help="Root folder containing .vtt files (will recurse).",
    )
    ap.add_argument(
        "--out_root",
        type=str,
        required=True,
        help="Output folder for per-video .segments.jsonl files.",
    )
    ap.add_argument(
        "--encoding",
        type=str,
        default="utf-8",
        help="File encoding to try first (fallback tries latin-1).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    args = ap.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    problems_path = out_root / "problems.jsonl"
    manifest_path = out_root / "manifest.json"

    vtt_files = sorted(in_root.rglob("*.vtt"))

    all_summaries: List[FileSummary] = []
    total_segments = 0
    total_bad_cues = 0
    total_empty_text = 0
    processed = 0
    skipped_existing = 0

    with problems_path.open("w", encoding="utf-8") as fprob:
        for p in vtt_files:
            video_id = p.stem  # stable ID: filename without extension
            out_path = out_root / f"{video_id}.segments.jsonl"

            if out_path.exists() and not args.overwrite:
                skipped_existing += 1
                continue

            # Read robustly
            raw = None
            try:
                raw = p.read_text(encoding=args.encoding)
            except UnicodeDecodeError:
                # Fallback
                raw = p.read_text(encoding="latin-1")

            segments, bad_cues = parse_vtt_to_segments(raw, video_id=video_id)

            empty_text_segments = sum(1 for s in segments if s.text_norm == "")

            # Write JSONL
            with out_path.open("w", encoding="utf-8") as fout:
                for s in segments:
                    fout.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")

            # Log problems (if any)
            if bad_cues > 0 or empty_text_segments > 0 or len(segments) == 0:
                fprob.write(
                    json.dumps(
                        {
                            "video_id": video_id,
                            "in_path": str(p),
                            "bad_cues": bad_cues,
                            "empty_text_segments": empty_text_segments,
                            "segments": len(segments),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            summary = FileSummary(
                video_id=video_id,
                in_path=str(p),
                out_path=str(out_path),
                segments=len(segments),
                empty_text_segments=empty_text_segments,
                bad_cues=bad_cues,
            )
            all_summaries.append(summary)

            total_segments += len(segments)
            total_bad_cues += bad_cues
            total_empty_text += empty_text_segments
            processed += 1

            if processed % 25 == 0:
                print(f"[progress] processed={processed}/{len(vtt_files)} segments_total={total_segments}")

    manifest = {
        "in_root": str(in_root),
        "out_root": str(out_root),
        "files_found": len(vtt_files),
        "files_processed": processed,
        "files_skipped_existing": skipped_existing,
        "total_segments": total_segments,
        "total_bad_cues": total_bad_cues,
        "total_empty_text_segments": total_empty_text,
        "schema": {
            "Segment": {
                "video_id": "str (filename stem)",
                "seg_id": "int (0..N-1 per video)",
                "t0": "float seconds",
                "t1": "float seconds",
                "text_raw": "str (merged cue lines with \\n, no whitespace normalization)",
                "text_norm": "str (minimal whitespace normalization only)",
                "segment_key": "str video_id|seg_id|t0ms|t1ms|sha1(text_norm)[:10]",
            }
        },
        "file_summaries": [asdict(s) for s in all_summaries],
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=============================================")
    print("[done]")
    print(f"files_found:           {len(vtt_files)}")
    print(f"files_processed:       {processed}")
    print(f"files_skipped_existing:{skipped_existing}")
    print(f"total_segments:        {total_segments}")
    print(f"total_bad_cues:        {total_bad_cues}")
    print(f"total_empty_text:      {total_empty_text}")
    print(f"manifest:              {manifest_path}")
    print(f"problems:              {problems_path}")
    print("=============================================")


if __name__ == "__main__":
    main()
