import os, json, argparse, glob
from pathlib import Path
import spacy


def iter_segments(paths):
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)

                sk = obj.get("segment_key", None)
                tx = obj.get("text_raw", None) or obj.get("text_norm", None)

                if sk is None or tx is None:
                    continue

                yield (sk, tx, obj.get("video_id", None), obj.get("seg_id", None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments_dir", required=True, help="Dir con *.segments.jsonl por video")
    ap.add_argument("--glob", default="*.segments.jsonl")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--spacy_model", default="fr_core_news_md")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="0=todo; para prueba pon 5000")
    args = ap.parse_args()

    seg_paths = sorted(glob.glob(os.path.join(args.segments_dir, args.glob)))
    if not seg_paths:
        raise FileNotFoundError(f"No encontré {args.glob} en {args.segments_dir}")

    print(f"[SEG] files={len(seg_paths)} from {args.segments_dir}")

    nlp = spacy.load(args.spacy_model)
    print("[SPACY] loaded:", args.spacy_model)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    batch = []
    batch_meta = []  # (segment_key, video_id, seg_id)

    def flush(out_f, batch, batch_meta):
        nonlocal written
        texts = [t for (_, t) in batch]
        docs = nlp.pipe(texts, batch_size=args.batch_size)

        for (sk, _), doc, (sk2, vid, seg) in zip(batch, docs, batch_meta):
            # sanity
            if sk != sk2:
                continue

            tokens = []
            for t in doc:
                tokens.append({
                    "i": int(t.i),
                    "text": t.text,
                    "start": int(t.idx),
                    "end": int(t.idx + len(t.text)),
                    "lemma": t.lemma_,
                    "pos": t.pos_,
                    "tag": t.tag_,
                    "is_stop": bool(t.is_stop),
                    "ent": (t.ent_type_ if t.ent_type_ else "O"),
                })

            row = {"segment_key": sk, "video_id": vid, "seg_id": seg, "tokens": tokens}
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
            if written % 5000 == 0:
                print(f"[PROG] written={written}")

    with open(out_path, "w", encoding="utf-8") as out:
        for sk, tx, vid, seg in iter_segments(seg_paths):
            batch.append((sk, tx))
            batch_meta.append((sk, vid, seg))

            if len(batch) >= args.batch_size:
                flush(out, batch, batch_meta)
                batch, batch_meta = [], []

            if args.limit and written >= args.limit:
                break

        if batch:
            flush(out, batch, batch_meta)

    print("[DONE] wrote:", str(out_path), "segments:", written)


if __name__ == "__main__":
    main()
