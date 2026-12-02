from pathlib import Path
import pandas as pd
from PIL import Image

root = Path("data/raw/txl_pbc/TXL-PBC")
meta = pd.read_excel(root / "metadata_file.xlsx")
print("kolom metadata:", meta.columns.tolist())
src_col = next(c for c in meta.columns if "source" in c.lower() and "url" not in c.lower())
name_col = next(c for c in meta.columns if "new" in c.lower())
print(meta[src_col].value_counts(), "\n")

meta["stem"] = meta[name_col].astype(str).str.replace(r"\.\w+$", "", regex=True)
rows = []
for split in ("train", "val", "test"):
    for p in (root / "images" / split).glob("*"):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            with Image.open(p) as im:
                rows.append({"stem": p.stem, "split": split, "w": im.width, "h": im.height})
img = pd.DataFrame(rows)

m = img.merge(meta[["stem", src_col]], on="stem", how="left")
print("citra:", len(img), "| tanpa pasangan metadata:", int(m[src_col].isna().sum()))
m["ukuran"] = m["w"].astype(str) + "x" + m["h"].astype(str)
print(pd.crosstab(m["ukuran"], m[src_col], margins=True))
print("ada ukuran dengan >1 sumber:", bool((m.groupby("ukuran")[src_col].nunique() > 1).any()))
m[["stem", "split", "ukuran", src_col]].to_csv("logs/source_by_image.csv", index=False)
print("tersimpan: logs/source_by_image.csv (dipakai untuk menghitung ulang Tabel 4 menurut sumber)")