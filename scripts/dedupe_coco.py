import json
from collections import Counter
from pathlib import Path

SRC_DST = {
    "data/processed/coco":       "data/processed/coco_dedup",
    "data/processed/coco_clean": "data/processed/coco_clean_dedup",
}
SPLITS = ("train", "val", "test", "test_unflagged")   # yang tidak ada dilewati

def key(a):
    return (a["image_id"], a["category_id"], tuple(round(v, 3) for v in a["bbox"]))

def main():
    print(f"{'berkas':34}{'sebelum':>9}{'duplikat':>9}{'sesudah':>9}{'citra terdampak':>16}  duplikat per kelas")
    for src, dst in SRC_DST.items():
        for sp in SPLITS:
            p = Path(src) / f"{sp}.json"
            if not p.exists():
                continue
            d = json.load(open(p))
            seen, keep, dups = set(), [], []
            for a in d["annotations"]:
                k = key(a)
                (dups if k in seen else keep).append(a)
                seen.add(k)
            for new_id, a in enumerate(keep, start=1):
                a["id"] = new_id
            d["annotations"] = keep
            out = Path(dst); out.mkdir(parents=True, exist_ok=True)
            json.dump(d, open(out / p.name, "w"))
            names = {c["id"]: c["name"] for c in d["categories"]}
            per = Counter(names[a["category_id"]] for a in dups)
            print(f"{str(p):34}{len(keep)+len(dups):>9}{len(dups):>9}{len(keep):>9}"
                  f"{len({a['image_id'] for a in dups}):>16}  {dict(per)}")
    print("selesai: berkas asli tidak diubah; keluaran di *_dedup/")

if __name__ == "__main__":
    main()