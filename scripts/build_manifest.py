"""Build the unified manifest and leakage-safe train/val/test splits.

Inputs : outputs/audit/<source>_files.csv  (from audit_dataset.py)
         data/label_map.csv                 (hand-edited label decisions)
Outputs: data/processed/manifest.csv        one row per image, with split and drop_reason
         data/processed/split_summary.csv   images and unique groups per label x split
         data/processed/build_report.txt

Rules, in order:
  1. label_map action: keep / drop / ood / segmentation
  2. global groups = per-source duplicate groups  U  exact MD5 matches anywhere
                     U  pHash near-duplicates within the same crop across sources
  3. a group whose images carry different labels is a label conflict: the whole group is excluded
  4. a kept label with fewer than MIN_GROUPS unique groups is excluded
  5. per crop, groups are assigned to train/val/test (70/15/15 of images), stratified by
     label x source, so no group ever spans two splits

Usage: python -I scripts/build_manifest.py [--seed 42] [--min-groups 30] [--max-dist 6]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
AUDIT = PROJECT / "outputs" / "audit"
OUT = PROJECT / "data" / "processed"
ROOTS = {  # where each audit's rel_path is relative to (relative to project root)
    "tomato_pk": "data/raw/tomato_pk/Dataset (raw)",
    "cotton_pb": "data/raw/cotton_pb",
    "plantcity": "data/raw/plantcity/originals",
    "nwrd": "data/raw/nwrd",
}
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def provenance_hint(name: str) -> str:
    """Best guess of where a tomato_pk image came from, from its file name (no metadata exists)."""
    n = name.lower()
    if re.match(r"(img_)?20\d{6}_\d{6}", n):
        return "phone_timestamp"
    if re.match(r"img-20\d{6}-wa\d+", n):
        return "whatsapp"
    if ".rf." in n:
        return "roboflow_export"
    if re.match(r"^[0-9a-f]{20,}", n) or re.search(r"(standard|unnamed|\d+x\d+|-\d{3,4})\.", n) or "-" in n:
        return "web_like"
    if re.match(r"(eb|lb|ss|hl|h)[_ ]*\(?\s*\d+\)?\.", n):
        return "series_prefix"
    return "unknown"


def load_rows(label_map: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for src, root in ROOTS.items():
        df = pd.read_csv(AUDIT / f"{src}_files.csv")
        df["source_dataset"] = src
        df["path"] = root + "/" + df["rel_path"]
        df["original_class"] = df["class_dir"].str.split("/").str[-1]
        df["src_group"] = src + ":" + df["group_id"].astype(str)
        if src == "nwrd":
            masks = df[df["original_class"] == "masks"].copy()
            df = df[df["original_class"] == "images"].copy()
            stem = lambda p: p.rsplit("/", 1)[0].replace("/images", "/masks") + "/" + Path(p).stem
            mask_by_stem = {stem(p.replace("/masks/", "/images/")): p for p in masks["path"]}
            df["mask_path"] = df["path"].map(lambda p: mask_by_stem.get(stem(p), ""))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["mask_path"] = df.get("mask_path", pd.Series("", index=df.index)).fillna("")

    lm = label_map.copy()
    exact = lm[lm["original_class"] != "*"].set_index(["source_dataset", "original_class"])
    wild = lm[lm["original_class"] == "*"].set_index("source_dataset")
    cols = ["crop", "label", "action", "note"]
    out = []
    for key, sub in df.groupby(["source_dataset", "original_class"]):
        if key in exact.index:
            vals = exact.loc[key, cols]
        elif key[0] in wild.index:
            vals = wild.loc[key[0], cols]
        else:
            raise SystemExit(f"No label_map row for {key}")
        sub = sub.copy()
        for c in cols:
            sub[c] = vals[c]
        out.append(sub)
    df = pd.concat(out, ignore_index=True)
    df["label"] = df["label"].fillna("")
    df["note"] = df["note"].fillna("")
    df["provenance_hint"] = np.where(
        df["source_dataset"] == "tomato_pk", df["rel_path"].str.split("/").str[-1].map(provenance_hint), "")
    return df


def build_groups(df: pd.DataFrame, max_dist: int) -> pd.Series:
    dsu = DSU(len(df))
    for key in ("src_group", "md5"):
        for idx in df.groupby(key).indices.values():
            for j in idx[1:]:
                dsu.union(idx[0], j)
    # cross-source / cross-label near duplicates within a crop
    for crop, sub in df[df["crop"] != "other"].groupby("crop"):
        idx = sub.index.to_numpy()
        hv = np.array([[int(x, 16) for x in v.split(";")] for v in sub["phash"]], dtype=np.uint64)
        h0 = hv[:, 0]
        for s in range(0, len(idx), 128):
            d = np.bitwise_count(hv[s:s + 128, None, :] ^ h0[None, :, None]).min(-1)
            for a, b in zip(*np.nonzero(d <= max_dist)):
                if a + s != b:
                    dsu.union(idx[a + s], idx[b])
    roots = pd.Series([dsu.find(i) for i in range(len(df))], index=df.index)
    codes = pd.factorize(roots)[0]
    return pd.Series([f"g{c:05d}" for c in codes], index=df.index)


def assign_splits(groups: pd.DataFrame, seed: int) -> dict:
    """groups: one row per group with columns group_id, strat_key, n. Greedy deficit fill per key."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, sub in groups.groupby("strat_key"):
        order = sub.iloc[rng.permutation(len(sub))]
        total = order["n"].sum()
        got = dict.fromkeys(RATIOS, 0)
        for gid, n in zip(order["group_id"], order["n"]):
            # give the group to the split furthest below its target share
            sp = max(RATIOS, key=lambda k: RATIOS[k] * total - got[k])
            out[gid] = sp
            got[sp] += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-groups", type=int, default=30)
    ap.add_argument("--max-dist", type=int, default=6)
    a = ap.parse_args()

    label_map = pd.read_csv(PROJECT / "data" / "label_map.csv", dtype=str, keep_default_na=False)
    df = load_rows(label_map)
    df["group_id"] = build_groups(df, a.max_dist)
    df["drop_reason"] = ""

    df.loc[~df["readable"].astype(bool), "drop_reason"] = "unreadable"
    df.loc[(df["action"] == "drop") & (df["drop_reason"] == ""), "drop_reason"] = "label_map_drop"

    # label conflicts: a group whose images map to different labels (dropped classes count as their own label)
    eff = np.where(df["action"] == "drop", "drop:" + df["original_class"], df["label"])
    n_lab = pd.Series(eff, index=df.index).groupby(df["group_id"]).transform("nunique")
    conflict = (n_lab > 1) & (df["drop_reason"] == "")
    df.loc[conflict, "drop_reason"] = "label_conflict"

    # minimum unique groups per kept classification label
    live = (df["action"] == "keep") & (df["drop_reason"] == "")
    g_per_label = df[live].groupby("label")["group_id"].nunique()
    small = g_per_label[g_per_label < a.min_groups].index
    df.loc[live & df["label"].isin(small), "drop_reason"] = f"fewer_than_{a.min_groups}_groups"

    # splits
    df["split"] = "excluded"
    df.loc[(df["action"] == "ood") & (df["drop_reason"] == ""), "split"] = "ood"
    todo = df[df["action"].isin(["keep", "segmentation"]) & (df["drop_reason"] == "")]
    g = (todo.groupby("group_id")
             .agg(label=("label", "first"), crop=("crop", "first"),
                  source=("source_dataset", lambda s: s.mode().iloc[0]), n=("path", "size"))
             .reset_index())
    g["strat_key"] = g["crop"] + "|" + g["label"] + "|" + g["source"]
    mapping = assign_splits(g, a.seed)
    df.loc[todo.index, "split"] = todo["group_id"].map(mapping)

    # hard checks
    spans = df[df["split"].isin(RATIOS)].groupby("group_id")["split"].nunique()
    assert (spans == 1).all(), "a group spans more than one split"
    lab_per_group = df[df["split"].isin(RATIOS)].groupby("group_id")["label"].nunique()
    assert (lab_per_group == 1).all(), "a split group carries more than one label"

    OUT.mkdir(parents=True, exist_ok=True)
    df.insert(0, "image_id", [f"img{i:06d}" for i in range(len(df))])
    cols = ["image_id", "path", "source_dataset", "original_class", "crop", "label", "action", "split",
            "drop_reason", "group_id", "width", "height", "md5", "given_split", "provenance_hint",
            "mask_path", "note"]
    df[cols].to_csv(OUT / "manifest.csv", index=False)

    used = df[df["split"].isin(RATIOS)]
    imgs = used.pivot_table(index=["crop", "label"], columns="split", values="path",
                            aggfunc="size", fill_value=0)[list(RATIOS)]
    grps = used.pivot_table(index=["crop", "label"], columns="split", values="group_id",
                            aggfunc="nunique", fill_value=0)[list(RATIOS)]
    summary = imgs.add_suffix("_images").join(grps.add_suffix("_groups"))
    summary["total_images"] = imgs.sum(axis=1)
    summary["total_groups"] = grps.sum(axis=1)
    summary.to_csv(OUT / "split_summary.csv")

    lines = [
        f"seed={a.seed} min_groups={a.min_groups} max_dist={a.max_dist}",
        f"rows: {len(df)}",
        "", "Rows by split:", df["split"].value_counts().to_string(),
        "", "Excluded rows by reason:", df.loc[df["split"] == "excluded", "drop_reason"].value_counts().to_string(),
        "", "Label conflicts by source/class:",
        df[df["drop_reason"] == "label_conflict"].groupby(["source_dataset", "original_class"]).size().to_string(),
        "", "Cross-source groups (same photo in two datasets):",
        str(int((used.groupby("group_id")["source_dataset"].nunique() > 1).sum())),
        "", "Split summary (images / unique groups):", summary.to_string(),
        "", "Split share of images per crop:",
        (used.groupby(["crop", "split"]).size().unstack()[list(RATIOS)]
             .pipe(lambda t: t.div(t.sum(axis=1), axis=0)).round(3).to_string()),
    ]
    if len(small):
        lines += ["", f"Labels dropped by the min-group rule: {list(small)}"]
    rep = "\n".join(lines)
    (OUT / "build_report.txt").write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
