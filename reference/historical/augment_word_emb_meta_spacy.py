import os
import json
import argparse
import glob
from pathlib import Path
import torch


def load_cache(cache_jsonl: str):
    """
    Carga el cache spaCy:
    segment_key -> lista de tokens con spans, is_stop, ent, etc.
    """
    cache = {}
    with open(cache_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            sk = obj.get("segment_key")
            toks = obj.get("tokens")
            if sk and toks:
                cache[sk] = toks
    return cache


def overlap(a0, a1, b0, b1) -> int:
    """Longitud de solapamiento entre [a0,a1) y [b0,b1)."""
    return max(0, min(a1, b1) - max(a0, b0))


def infer_flags(word_meta: dict, tokens: list, ent_keep=("PER", "ORG", "LOC", "MISC")):
    """
    Dado el meta de una palabra (char_start/char_end) y los tokens spaCy
    del segmento, decide:
      - is_stopword
      - is_name (NER)
    """
    cs = word_meta.get("char_start")
    ce = word_meta.get("char_end")

    if cs is None or ce is None or ce <= cs:
        return None, None

    cs = int(cs)
    ce = int(ce)

    overlapped = []
    for t in tokens:
        ov = overlap(cs, ce, t["start"], t["end"])
        if ov > 0:
            overlapped.append((ov, t))

    if not overlapped:
        return None, None

    # ordenar por mayor solapamiento
    overlapped.sort(key=lambda x: x[0], reverse=True)

    # stopword: todos los tokens solapados son stop
    is_stop = all(bool(t["is_stop"]) for _, t in overlapped)

    # nombre: alguno es entidad nombrada
    is_name = any(t["ent"] in ent_keep for _, t in overlapped)

    return bool(is_stop), bool(is_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--word_emb_dir", required=True,
                    help="Dir con word_emb_part_*.pt originales")
    ap.add_argument("--out_dir", required=True,
                    help="Dir de salida (copias con meta enriquecido)")
    ap.add_argument("--cache_jsonl", required=True,
                    help="spacy_cache_fr.jsonl")
    ap.add_argument("--glob", default="word_emb_part_*.pt")
    ap.add_argument("--ent_keep", default="PER,ORG,LOC,MISC",
                    help="Etiquetas NER que cuentan como nombre")
    args = ap.parse_args()

    ent_keep = tuple(x.strip() for x in args.ent_keep.split(",") if x.strip())

    print("[LOAD] spaCy cache:", args.cache_jsonl)
    cache = load_cache(args.cache_jsonl)
    print(f"[CACHE] segments loaded: {len(cache):,}")

    in_paths = sorted(glob.glob(os.path.join(args.word_emb_dir, args.glob)))
    if not in_paths:
        raise FileNotFoundError(
            f"No encontré {args.glob} en {args.word_emb_dir}"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    set_stop = 0
    set_name = 0
    miss_seg = 0
    miss_align = 0

    for p in in_paths:
        print("[LOAD]", os.path.basename(p))
        obj = torch.load(p, map_location="cpu")
        meta = obj.get("meta", [])

        for m in meta:
            total += 1
            sk = m.get("segment_key")
            if not sk or sk not in cache:
                miss_seg += 1
                continue

            toks = cache[sk]
            is_stop, is_name = infer_flags(m, toks, ent_keep=ent_keep)

            if is_stop is None and is_name is None:
                miss_align += 1
                continue

            m["is_stopword"] = is_stop
            m["is_name"] = is_name

            if is_stop:
                set_stop += 1
            if is_name:
                set_name += 1

        out_p = out_dir / os.path.basename(p)
        torch.save(obj, str(out_p))
        print("[SAVE]", out_p)

    print("\n[DONE]")
    print(" total_words:", total)
    print(" set_stopword_true:", set_stop)
    print(" set_name_true:", set_name)
    print(" miss_segment_key:", miss_seg)
    print(" miss_char_alignment:", miss_align)


if __name__ == "__main__":
    main()
