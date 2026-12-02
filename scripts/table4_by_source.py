import pandas as pd

d = pd.read_csv("data/processed/boxes.csv")
print("kelas:", d["cls"].unique().tolist(), "| split:", d["split"].unique().tolist())
print("citra per split (harus 787/239/126 bila boxes.csv = split bersih):",
      d.groupby("split")["image_id"].nunique().to_dict())

NAMA = {"256x256": "BCDD", "360x363": "PBC", "366x369": "PBC", "575x575": "Raabin-WBC", "640x480": "BCCD"}
d["ukuran"] = d["W"].astype(int).astype(str) + "x" + d["H"].astype(int).astype(str)
d["dataset"] = d["ukuran"].map(NAMA)
assert d["dataset"].notna().all(), d.loc[d["dataset"].isna(), "ukuran"].unique()

plt = d["cls"].str.contains("plate", case=False)
n_plt = int(plt.sum())
rows = []
for ds, g in d.groupby("dataset"):
    gp = g[plt.loc[g.index]]
    imgs = g.groupby("split")["image_id"].nunique()
    pl = gp.groupby("split").size()
    f = lambda s: "/".join(str(int(s.get(k, 0))) for k in ("train", "val", "test"))
    rows.append({
        "Sumber": ds,
        "Citra (train/val/test)": f(imgs),
        "Platelet (train/val/test)": f(pl),
        "Platelet (% dari total)": round(100 * len(gp) / n_plt, 1),
        "Platelet per citra": round(len(gp) / g.groupby(["split", "image_id"]).ngroups, 2),
        "Median sqrt(luas) platelet (px)": round(gp["sqrt_area"].median(), 1),
    })
print(pd.DataFrame(rows).to_string(index=False))