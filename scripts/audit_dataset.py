"""Phase 1 dataset audit for the CS455 Pakistan crop disease project.

For one extracted dataset folder it records, per image file:
  relative path, class folder, extension, bytes, width, height, colour mode,
  readable flag, MD5 (exact duplicates) and a 64-bit perceptual hash (near duplicates).
Near duplicates are searched inside each class folder (augmented copies of an
original stay in its class) and joined into `group_id`s so a later split can keep
related images in the same partition.

Usage (run from anywhere; keep the data folder out of the current directory):
    python -I scripts/audit_dataset.py --root "D:/DL project/data/raw/tomato_pk" --name tomato_pk
    python -I scripts/audit_dataset.py --archives "D:/DL project"     # checksums of downloaded .zip/.rar files

Outputs go to  <project>/outputs/audit/:
    <name>_files.csv     one row per file
    <name>_classes.csv   counts per class folder
    <name>_report.txt    human-readable summary
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # NWRD images are very large; they are trusted research data, not web uploads

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ARCHIVE_EXT = {".zip", ".rar", ".7z", ".tar", ".gz"}
PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "outputs" / "audit"


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _phash32(small: np.ndarray) -> int:
    low = cv2.dct(np.ascontiguousarray(small))[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def phash_d8(gray: np.ndarray) -> list[int]:
    """DCT perceptual hash of the image under all 8 flips/90-degree rotations.
    Index 0 is the image as stored; the rest let flipped/rotated augmented copies match."""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = []
    for k in range(4):
        r = np.rot90(small, k)
        out += [_phash32(r), _phash32(np.fliplr(r))]
    return out


def inspect(args: tuple[str, str]) -> dict:
    root, rel = args
    path = Path(root) / rel
    row = {
        "rel_path": rel.replace("\\", "/"),
        "class_dir": str(Path(rel).parent).replace("\\", "/"),
        "ext": path.suffix.lower(),
        "bytes": path.stat().st_size,
        "width": None, "height": None, "mode": None, "format": None,
        "readable": False, "error": "", "md5": file_md5(path), "phash": None,
    }
    try:
        with Image.open(path) as im:
            row["width"], row["height"] = im.size
            row["mode"], row["format"] = im.mode, im.format
            im.draft("L", (128, 128))  # fast reduced JPEG decode; still forces a real decode
            gray = np.asarray(im.convert("L"))
        row["phash"] = ";".join(f"{h:016x}" for h in phash_d8(gray))
        row["readable"] = True
    except Exception as e:  # corrupt / truncated / wrong extension
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    return row


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def assign_groups(df: pd.DataFrame, max_dist: int) -> pd.DataFrame:
    """group_id joins exact duplicates (anywhere) and pHash near-duplicates (same class folder)."""
    dsu = DSU(len(df))
    for _, idx in df.groupby("md5").groups.items():
        idx = list(idx)
        for j in idx[1:]:
            dsu.union(idx[0], j)

    ok = df[df["readable"]]
    # compare within the class *name* (last folder), so train/X and test/X are checked against each other
    for _, sub in ok.groupby(ok["class_dir"].map(lambda s: s.rsplit("/", 1)[-1].strip().lower())):
        idx = sub.index.to_numpy()
        if len(idx) < 2:
            continue
        hv = np.array([[int(x, 16) for x in v.split(";")] for v in sub["phash"]], dtype=np.uint64)  # n x 8
        h0 = hv[:, 0]
        step = 256
        for s in range(0, len(idx), step):
            # min Hamming distance over the 8 orientations of the block vs. all stored hashes
            d = np.bitwise_count(hv[s:s + step, None, :] ^ h0[None, :, None]).min(-1)
            ii, jj = np.nonzero(d <= max_dist)
            for a, b in zip(ii + s, jj):
                if a != b:
                    dsu.union(idx[a], idx[b])

    roots = [dsu.find(i) for i in range(len(df))]
    df["group_id"] = pd.factorize(pd.Series(roots))[0]
    df["group_size"] = df.groupby("group_id")["rel_path"].transform("size")
    # publisher's split folder (train/val/test) if the path has one
    split_names = {"train", "val", "valid", "validation", "test"}
    df["given_split"] = df["rel_path"].map(
        lambda p: next((x.lower() for x in p.split("/")[:-1] if x.lower() in split_names), ""))
    return df


def audit(root: Path, name: str, workers: int, max_dist: int) -> None:
    files = sorted(
        str(p.relative_to(root)) for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXT
    )
    others = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() not in IMG_EXT]
    if not files:
        sys.exit(f"No image files found under {root}")
    print(f"[{name}] {len(files)} image files, {len(others)} non-image files. Inspecting...")

    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(inspect, [(str(root), f) for f in files], chunksize=64))
    df = pd.DataFrame(rows)
    df.insert(0, "source_dataset", name)
    df = assign_groups(df, max_dist)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"{name}_files.csv", index=False)

    cls = (df.groupby("class_dir")
             .agg(images=("rel_path", "size"),
                  unreadable=("readable", lambda s: int((~s).sum())),
                  groups=("group_id", "nunique"),
                  median_w=("width", "median"), median_h=("height", "median"))
             .sort_values("images", ascending=False))
    cls.to_csv(OUT_DIR / f"{name}_classes.csv")

    exact_dup_files = int(df.duplicated("md5", keep=False).sum())
    lines = [
        f"Dataset: {name}", f"Root: {root}",
        f"Image files: {len(df)}   Non-image files: {len(others)}",
        f"Unreadable: {int((~df['readable']).sum())}",
        f"Class folders: {df['class_dir'].nunique()}",
        f"Imbalance ratio (max/min class): {cls['images'].max() / max(cls['images'].min(), 1):.1f}",
        f"Files in exact-duplicate sets (MD5): {exact_dup_files}",
        f"Groups after near-duplicate merge (pHash <= {max_dist}): {df['group_id'].nunique()}  "
        f"(files in multi-image groups: {int((df['group_size'] > 1).sum())})",
    ]
    if (df["given_split"] != "").any():
        spans = df.groupby("group_id")["given_split"].nunique()
        leaky = spans[spans > 1].index
        n_leak = int(df["group_id"].isin(leaky).sum())
        lines += [
            f"Publisher split folders: {df['given_split'].value_counts().to_dict()}",
            f"LEAKAGE: {len(leaky)} duplicate groups ({n_leak} files) span more than one given split",
        ]
        for sp in ("val", "test"):
            sub = df[df["given_split"] == sp]
            if len(sub):
                tr_groups = set(df.loc[df["given_split"] == "train", "group_id"])
                pct = sub["group_id"].isin(tr_groups).mean()
                lines.append(f"  {sp} images with a duplicate in train: {pct:.1%}")
    lines += [
        "", "Extensions:", df["ext"].value_counts().to_string(),
        "", "Colour modes:", df["mode"].value_counts(dropna=False).to_string(),
        "", "Width / height:", df[["width", "height"]].describe().round(0).to_string(),
        "", "Per class folder:", cls.to_string(),
    ]
    if others:
        lines += ["", "Non-image files (first 30):", *[str(p.relative_to(root)) for p in others[:30]]]
    bad = df[~df["readable"]]
    if len(bad):
        lines += ["", "Unreadable files (first 30):", bad[["rel_path", "error"]].head(30).to_string(index=False)]
    report = "\n".join(lines)
    (OUT_DIR / f"{name}_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved to {OUT_DIR}")


def archive_checksums(folder: Path) -> None:
    rows = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in ARCHIVE_EXT:
            print(f"hashing {p.name} ...")
            rows.append({"archive": p.name, "bytes": p.stat().st_size, "sha256": file_sha256(p)})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "archive_checksums.csv", index=False)
    print(out.to_string(index=False) if rows else "No archives found.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, help="extracted dataset folder")
    ap.add_argument("--name", help="short dataset id, e.g. tomato_pk, cotton_pb, plantcity, nwrd")
    ap.add_argument("--archives", type=Path, help="folder holding downloaded archives to checksum")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-dist", type=int, default=6, help="pHash Hamming distance for near-duplicates")
    a = ap.parse_args()
    if a.archives:
        archive_checksums(a.archives)
    if a.root:
        if not a.name:
            ap.error("--name is required with --root")
        audit(a.root.resolve(), a.name, a.workers, a.max_dist)
    if not (a.archives or a.root):
        ap.print_help()
