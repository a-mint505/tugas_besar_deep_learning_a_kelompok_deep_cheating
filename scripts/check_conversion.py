import json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path("data/raw/txl_pbc/TXL-PBC")
JSONS = {
    "official/train": "data/processed/coco/train.json",
    "official/val": "data/processed/coco/val.json",
    "official/test": "data/processed/coco/test.json",
    "clean/train": "data/processed/coco_clean/train.json",
    "clean/val": "data/processed/coco_clean/val.json",
    "clean/test": "data/processed/coco_clean/test.json",
}
TOL = 0.5  # piksel; kotak dihitung terpotong bila melewati batas citra lebih dari TOL

def index_files():
    lab, img = {}, {}
    for sp in ("train", "val", "test"):
        for p in (ROOT / "labels" / sp).glob("*.txt"):
            lab[p.stem] = p
        for p in (ROOT / "images" / sp).glob("*"):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                img[p.stem] = p
    return lab, img

def yolo_boxes(path, W, H):
    out = []
    for line in path.read_text().splitlines():
        s = line.split()
        if len(s) < 5:
            continue
        c, cx, cy, w, h = int(s[0]), *map(float, s[1:5])
        out.append((c, cx*W - w*W/2, cy*H - h*H/2, cx*W + w*W/2, cy*H + h*H/2))
    return out

def clip_info(b, W, H):
    c, x1, y1, x2, y2 = b
    over = max(-x1, -y1, x2 - W, y2 - H)
    clipped = over > TOL
    x1c, y1c, x2c, y2c = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    dropped = (x2c - x1c) < 1 or (y2c - y1c) < 1
    return clipped, dropped

def counts():
    lab, _ = index_files()
    print(f"{'berkas':16}{'citra':>7}{'YOLO':>8}{'COCO':>8}{'dibuang':>9}{'terpotong':>11}{'cocok':>7}")
    for name, jp in JSONS.items():
        if not Path(jp).exists():
            print(f"{name:16} (tidak ada: {jp})"); continue
        d = json.load(open(jp))
        n_yolo = n_drop = n_clip = n_any = 0
        max_over = 0.0
        for im in d["images"]:
            stem = Path(im["file_name"]).stem
            for b in yolo_boxes(lab[stem], im["width"], im["height"]):
                n_yolo += 1
                cl, dr = clip_info(b, im["width"], im["height"])
                ov = max(-b[1], -b[2], b[3] - im["width"], b[4] - im["height"])
                n_any += ov > 1e-6
                max_over = max(max_over, ov)
                n_drop += dr
                n_clip += (cl and not dr)
        n_coco = len(d["annotations"])
        ok = "ya" if n_coco == n_yolo - n_drop else "TIDAK"
        print(f"{name:16}{len(d['images']):>7}{n_yolo:>8}{n_coco:>8}{n_drop:>9}{n_clip:>11}{ok:>7}   (melewati batas berapa pun: {n_any}; selisih terbesar: {max_over:.2f} px)")

def visual(seed=42, tile_w=480, cols=4, quota={"train": 8, "val": 6, "test": 6}):
    lab, img = index_files()
    rng = random.Random(seed)
    colors = {1: "#2255ff", 2: "#ff2222", 3: "#00aa33"}
    picks = []  # (split, image_dict, anns)
    cats = {}
    for sp, k in quota.items():
        jp = JSONS[f"official/{sp}"]
        d = json.load(open(jp))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        ims = list(d["images"])
        plt = [i for i in ims if any(a["category_id"] == 3 for a in by.get(i["id"], []))]
        clp = [i for i in ims if any(clip_info(b, i["width"], i["height"])[0]
               for b in yolo_boxes(lab[Path(i["file_name"]).stem], i["width"], i["height"]))]
        chosen = []
        for pool, m in ((plt, (k + 1) // 2), (clp, max(1, k // 4)), (ims, k)):
            pool = [i for i in pool if i not in chosen]
            rng.shuffle(pool)
            chosen += pool[:m if pool is not ims else k - len(chosen)]
        chosen = chosen[:k]
        picks += [(sp, i, by.get(i["id"], [])) for i in chosen]
    tiles, rows = [], []
    for sp, i, anns in picks:
        im = Image.open(img[Path(i["file_name"]).stem]).convert("RGB")
        sc = tile_w / im.width
        im = im.resize((tile_w, int(im.height * sc)))
        dr = ImageDraw.Draw(im)
        for a in anns:
            x, y, w, h = a["bbox"]
            dr.rectangle([x * sc, y * sc, (x + w) * sc, (y + h) * sc],
                         outline=colors.get(a["category_id"], "#000"), width=2)
        ImageDraw.Draw(im).text((4, 4), f"{sp} {Path(i['file_name']).stem[:8]}", fill="#000")
        tiles.append(im)
        rows.append((sp, i["file_name"], len(anns)))
    th = max(t.height for t in tiles)
    rws = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rws * th), "white")
    for k, t in enumerate(tiles):
        canvas.paste(t, ((k % cols) * tile_w, (k // cols) * th))
    Path("figures").mkdir(exist_ok=True)
    canvas.save("figures/conversion_check.png")
    with open("figures/conversion_check_list.csv", "w") as f:
        f.write("split,file_name,n_kotak_coco\n"); f.writelines(f"{a},{b},{c}\n" for a, b, c in rows)
    print(f"{len(tiles)} citra; tersimpan figures/conversion_check.png dan conversion_check_list.csv")
    print("legenda: biru=WBC(1), merah=RBC(2), hijau=Platelets(3); kategori:", cats)

if __name__ == "__main__":
    {"counts": counts, "visual": visual}[sys.argv[1]]()