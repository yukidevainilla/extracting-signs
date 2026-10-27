import os, json, time, argparse
from pathlib import Path
from collections import defaultdict, OrderedDict

import torch
import h5py


def atomic_torch_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def parse_segment_key_ms(segment_key: str):
    # '0004d291e4.fr|0|3120|6440|hash'
    if not segment_key:
        return None
    parts = str(segment_key).split("|")
    if len(parts) < 4:
        return None
    try:
        seg_id = int(parts[1])
        start_ms = int(parts[2])
        end_ms = int(parts[3])
    except Exception:
        return None
    return seg_id, start_ms, end_ms


def vid_base(video_id: str) -> str:
    v = str(video_id).strip().lower()
    return v.split(".", 1)[0]


def overlaps_interval(s: float, e: float, a: float, b: float) -> bool:
    return not (e < a or s > b)


def load_h5_index_jsonl(index_path: str):
    """
    h5_index.jsonl rows expected like:
      {"k": "...", "vid": "...", "seg_id": int, "s": float, "e": float, "c": float}
    """
    idx = defaultdict(list)  # (vid, seg_id) -> list of (c,s,e,k)
    vids = set()
    n = 0
    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            k = o["k"]
            v = o["vid"]
            seg = int(o["seg_id"])
            c = float(o["c"])
            s = float(o["s"])
            e = float(o["e"])
            idx[(v, seg)].append((c, s, e, k))
            vids.add(v)
            n += 1
    # sort by center
    for kk in idx:
        idx[kk].sort(key=lambda x: x[0])
    return idx, vids, n


class SegmentCache:
    """
    Carga todos los embeddings de clips para (vid, seg_id) una sola vez y los cachea (LRU).
    """
    def __init__(self, h5, max_segments=64, dtype="float16"):
        self.h5 = h5
        self.max_segments = max_segments
        self.dtype = dtype
        self.cache = OrderedDict()  # (vid,seg) -> dict

    def get(self, seg_tuple, clips):
        if seg_tuple in self.cache:
            self.cache.move_to_end(seg_tuple)
            return self.cache[seg_tuple]

        keys = [k for (_, _, _, k) in clips]
        starts = [s for (_, s, _, _) in clips]
        ends = [e for (_, _, e, _) in clips]
        centers = [c for (c, _, _, _) in clips]

        vecs = []
        for k in keys:
            v = self.h5[k][...]
            vecs.append(torch.from_numpy(v))
        emb = torch.stack(vecs, dim=0)  # (K,768) float32
        emb = emb.to(torch.float16 if self.dtype == "float16" else torch.float32)

        data = {"keys": keys, "starts": starts, "ends": ends, "centers": centers, "emb": emb}
        self.cache[seg_tuple] = data
        self.cache.move_to_end(seg_tuple)

        while len(self.cache) > self.max_segments:
            self.cache.popitem(last=False)

        return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--word_emb_dir", required=True)
    ap.add_argument("--sign_h5", required=True)
    ap.add_argument("--h5_index", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--margin_sec", type=float, default=0.25,
                    help="margen aplicado al rango [0, seg_len] relativo del segmento")
    ap.add_argument("--max_clips_per_seg", type=int, default=256)
    ap.add_argument("--max_items_per_shard", type=int, default=20000,
                    help="cuántos items (palabras) por shard")
    ap.add_argument("--video_dtype", choices=["float16","float32"], default="float16")
    ap.add_argument("--cache_segments", type=int, default=64)
    ap.add_argument("--save_index", action="store_true")

    # === NUEVO: filtros spaCy ya inyectados en meta ===
    ap.add_argument("--drop_stopwords", action="store_true",
                    help="si meta['is_stopword']==True, se descarta")
    ap.add_argument("--drop_names", action="store_true",
                    help="si meta['is_name']==True, se descarta")
    ap.add_argument("--keep_ner", default="PER,ORG,LOC,MISC",
                    help="solo informativo; tus is_name ya fue calculado con esto (se guarda en manifest).")

    args = ap.parse_args()
    keep_ner = [x.strip() for x in str(args.keep_ner).split(",") if x.strip()]

    word_dir = Path(args.word_emb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = sorted(word_dir.glob("word_emb_part_*.pt"))
    if not parts:
        raise SystemExit(f"No word_emb_part_*.pt en {word_dir}")

    print("[LOAD] h5_index...")
    h5_idx, h5_vids, nkeys = load_h5_index_jsonl(args.h5_index)
    print(f"[H5_INDEX] keys={nkeys:,} unique_vids={len(h5_vids):,} unique_(vid,seg)={len(h5_idx):,}")

    h5 = h5py.File(args.sign_h5, "r")
    cache = SegmentCache(h5, max_segments=args.cache_segments, dtype=args.video_dtype)

    index_f = None
    if args.save_index:
        index_f = open(out_dir / "train_index.jsonl", "w", encoding="utf-8")

    stats = {
        "written": 0,
        "skip_vid_not_in_h5": 0,
        "skip_seg_not_in_h5": 0,
        "skip_bad_segment_key": 0,
        "skip_empty_clips": 0,
        "trunc_clips": 0,

        # NUEVO
        "skip_stopword": 0,
        "skip_name": 0,

        "margin_sec": args.margin_sec,
        "max_clips_per_seg": args.max_clips_per_seg,
        "max_items_per_shard": args.max_items_per_shard,
        "video_dtype": args.video_dtype,
        "cache_segments": args.cache_segments,
        "word_parts": [p.name for p in parts],

        # NUEVO (para trazabilidad científica)
        "drop_stopwords": bool(args.drop_stopwords),
        "drop_names": bool(args.drop_names),
        "keep_ner": keep_ner,
    }

    shard_idx = 0
    shard_items = []

    def flush():
        nonlocal shard_idx, shard_items
        if not shard_items:
            return
        out_pt = out_dir / f"train_shard_{shard_idx:04d}.pt"
        atomic_torch_save(shard_items, out_pt)
        print(f"[SAVE] {out_pt.name} items={len(shard_items):,}")
        shard_idx += 1
        shard_items = []

    t0_all = time.time()

    for wp in parts:
        print(f"\n[WORD] loading {wp.name} ...")
        payload = torch.load(wp, map_location="cpu")
        emb = payload["emb"]         # (N,768)
        meta = payload["meta"]       # list of dicts
        N = int(emb.shape[0])
        print(f"[WORD] rows={N:,}")

        for i in range(N):
            m = meta[i]

            # === NUEVO: filtros (requieren que ya hayas corrido augment_word_emb_meta_spacy.py) ===
            if args.drop_stopwords and bool(m.get("is_stopword", False)):
                stats["skip_stopword"] += 1
                continue
            if args.drop_names and bool(m.get("is_name", False)):
                stats["skip_name"] += 1
                continue

            vid_raw = m.get("video_id", None)
            if not vid_raw:
                stats["skip_vid_not_in_h5"] += 1
                continue
            v = vid_base(vid_raw)
            if v not in h5_vids:
                stats["skip_vid_not_in_h5"] += 1
                continue

            segkey = m.get("segment_key", None)
            parsed = parse_segment_key_ms(segkey)
            if parsed is None:
                stats["skip_bad_segment_key"] += 1
                continue
            seg_id, seg_start_ms, seg_end_ms = parsed
            seg_id = int(seg_id)

            # segmento debe existir en H5
            clips = h5_idx.get((v, seg_id), None)
            if not clips:
                stats["skip_seg_not_in_h5"] += 1
                continue

            seg_start_abs = seg_start_ms / 1000.0
            seg_end_abs = seg_end_ms / 1000.0
            seg_len = seg_end_abs - seg_start_abs
            if seg_len <= 0:
                stats["skip_bad_segment_key"] += 1
                continue

            # clips dentro de todo el segmento (tiempos relativos 0..seg_len)
            a = 0.0 - args.margin_sec
            b = float(seg_len) + args.margin_sec

            seg_data = cache.get((v, seg_id), clips)

            sel = []
            for j, (s, e) in enumerate(zip(seg_data["starts"], seg_data["ends"])):
                if overlaps_interval(float(s), float(e), a, b):
                    sel.append(j)
                    if len(sel) >= args.max_clips_per_seg:
                        break

            if not sel:
                stats["skip_empty_clips"] += 1
                continue

            if len(sel) >= args.max_clips_per_seg:
                stats["trunc_clips"] += 1

            video_emb = seg_data["emb"][sel, :]  # (K,768) float16/32
            text_emb = emb[i].to(torch.float32)

            token = m.get("word_norm", m.get("word_raw", None))
            if token is None:
                token = ""

            meta_out = dict(m)
            meta_out["yt_id"] = v
            meta_out["video_id_raw"] = str(vid_raw)
            meta_out["seg_id"] = int(seg_id)
            meta_out["seg_start_abs"] = float(seg_start_abs)
            meta_out["seg_end_abs"] = float(seg_end_abs)
            meta_out["seg_len"] = float(seg_len)

            # act_s/act_e ABSOLUTOS (por compatibilidad con trainers)
            meta_out["act_s"] = float(seg_start_abs)
            meta_out["act_e"] = float(seg_end_abs)

            meta_out["token"] = token
            meta_out["sign_keys"] = [seg_data["keys"][j] for j in sel]
            meta_out["sign_times_rel"] = [(float(seg_data["starts"][j]), float(seg_data["ends"][j])) for j in sel]

            item = {"text": text_emb, "video": video_emb, "meta": meta_out}
            shard_items.append(item)

            if index_f is not None:
                index_f.write(json.dumps({
                    "yt_id": v,
                    "seg_id": int(seg_id),
                    "token": token,
                    "n_clips": int(video_emb.shape[0]),
                    "out_shard": int(shard_idx),
                    "out_local": int(len(shard_items)-1),
                }, ensure_ascii=False) + "\n")

            stats["written"] += 1

            if len(shard_items) >= args.max_items_per_shard:
                flush()

            if stats["written"] % 20000 == 0:
                dt = time.time() - t0_all
                print(f"[PROG] written={stats['written']:,} "
                      f"skip_stop={stats['skip_stopword']:,} "
                      f"skip_name={stats['skip_name']:,} "
                      f"skip_vid={stats['skip_vid_not_in_h5']:,} "
                      f"skip_seg={stats['skip_seg_not_in_h5']:,} "
                      f"skip_emptyclips={stats['skip_empty_clips']:,} "
                      f"time={dt/60:.1f}min")

    flush()

    if index_f is not None:
        index_f.close()
    h5.close()

    with open(out_dir / "manifest_train_shards.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n[DONE]")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
