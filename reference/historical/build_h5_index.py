import argparse, json, re
import h5py
from tqdm import tqdm

# Keys ejemplo:
# 0004d291e4_0000_0_000_0_280
# vid=0004d291e4
# seg_id=0000
# start_ms=0_000  end_ms=0_280  (en ms, pero separado por '_' por grupos)
#
# En tus keys parece que el tiempo está en "chunks" tipo 0_280 => 280 ms
# entonces: ms = int(a)*1000 + int(b)  (porque a es segundos y b es ms)
# y luego sec = ms/1000.0

def parse_key(k: str):
    parts = k.split("_")
    if len(parts) < 6:
        return None

    vid = parts[0]
    try:
        seg_id = int(parts[1])
        s_sec = int(parts[2])
        s_ms = int(parts[3])
        e_sec = int(parts[4])
        e_ms = int(parts[5])
    except Exception:
        return None

    start_ms = s_sec * 1000 + s_ms
    end_ms   = e_sec * 1000 + e_ms
    s = start_ms / 1000.0
    e = end_ms / 1000.0
    c = (s + e) / 2.0
    return vid, seg_id, s, e, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--container", default="/",
                    help='Grupo dentro del h5. En tu caso "/" porque las keys cuelgan de root.')
    args = ap.parse_args()

    h5 = h5py.File(args.h5, "r")

    grp = h5[args.container] if args.container != "/" else h5
    keys = list(grp.keys())

    wrote = 0
    skipped = 0

    with open(args.out, "w", encoding="utf-8") as f:
        for k in tqdm(keys, desc="Indexing H5"):
            parsed = parse_key(k)
            if parsed is None:
                skipped += 1
                continue
            vid, seg_id, s, e, c = parsed
            f.write(json.dumps({
                "k": k,
                "vid": vid,
                "seg_id": seg_id,
                "s": s,
                "e": e,
                "c": c
            }, ensure_ascii=False) + "\n")
            wrote += 1

    h5.close()
    print(f"[DONE] wrote={wrote:,} skipped={skipped:,} -> {args.out}")


if __name__ == "__main__":
    main()
