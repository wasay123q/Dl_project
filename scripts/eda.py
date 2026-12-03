"""EDA figures and tables for the Phase 1 report, generated from data/processed/manifest.csv.

Outputs (outputs/eda/):
  class_distribution.png      images per label, per crop, coloured by source dataset
  tomato_pk_provenance.png    what kind of file each Tomato-Pakistan class is made of
  image_size_by_label.png     long-side resolution per label (log scale), by source
  samples_<crop>.png          example training images per label
  samples_wheat.png           NWRD images with the rust mask outlined
  eda_summary.csv / .txt      per-label counts, groups, imbalance ratios

Usage: python -I scripts/eda.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs" / "eda"

# Reference categorical palette, fixed order (slots 1-3 validate all-pairs).
SLOT = ["#257de0", "#f47230", "#00b894"]
SOURCE_COLOR = {"tomato_pk": SLOT[0], "plantcity": SLOT[1], "cotton_pb": SLOT[2]}
SOURCE_NAME = {"tomato_pk": "Tomato Pakistan", "plantcity": "PlantCity", "cotton_pb": "Cotton S. Punjab"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SPLITS = ["train", "val", "test"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def short(label: str) -> str:
    return label.split("__", 1)[1].replace("_", " ")


def style_axis(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def class_distribution(used: pd.DataFrame):
    crops = ["tomato", "maize", "cotton"]
    heights = [used[used.crop == c].label.nunique() for c in crops]
    fig, axes = plt.subplots(len(crops), 1, figsize=(8, 0.32 * sum(heights) + 2.2),
                             gridspec_kw={"height_ratios": heights})
    for ax, crop in zip(axes, crops):
        sub = used[used.crop == crop]
        tab = sub.pivot_table(index="label", columns="source_dataset", values="path",
                              aggfunc="size", fill_value=0)
        tab = tab.loc[tab.sum(axis=1).sort_values().index]
        groups = sub.groupby("label").group_id.nunique()
        left = np.zeros(len(tab))
        for src in [s for s in SOURCE_COLOR if s in tab.columns]:
            ax.barh(range(len(tab)), tab[src], left=left, height=0.62, color=SOURCE_COLOR[src],
                    edgecolor="white", linewidth=1.5, label=SOURCE_NAME[src])
            left += tab[src].to_numpy()
        for i, lab in enumerate(tab.index):
            ax.text(left[i], i, f"  {int(left[i])} img · {groups[lab]} unique", va="center",
                    fontsize=8, color=INK2)
        ax.set_yticks(range(len(tab)), [short(l) for l in tab.index])
        ratio = tab.sum(axis=1).max() / tab.sum(axis=1).min()
        ax.set_title(f"{crop.capitalize()}: {int(tab.values.sum())} images, "
                     f"{sub.group_id.nunique()} unique groups, imbalance {ratio:.1f}:1", loc="left")
        ax.set_xlim(0, left.max() * 1.35)
        style_axis(ax)
    handles = {h.get_label(): h for ax in axes for h in ax.get_legend_handles_labels()[0]}
    fig.legend(handles.values(), handles.keys(), loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(1, 1.0))
    axes[-1].set_xlabel("Images (after de-duplication / exclusions)")
    fig.suptitle("Class distribution of the unified dataset", x=0.01, ha="left",
                 fontweight="bold", fontsize=12, color=INK, y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "class_distribution.png")
    plt.close(fig)


def provenance(m: pd.DataFrame):
    t = m[(m.source_dataset == "tomato_pk") & (m.action == "keep")].copy()
    kind = {"phone_timestamp": "Phone photo (timestamp / WhatsApp name)", "whatsapp": "Phone photo (timestamp / WhatsApp name)",
            "web_like": "Web download / Roboflow export", "roboflow_export": "Web download / Roboflow export",
            "series_prefix": "Unclear (numbered series / other)", "unknown": "Unclear (numbered series / other)"}
    t["kind"] = t.provenance_hint.map(kind)
    order = list(dict.fromkeys(kind.values()))
    tab = t.pivot_table(index="label", columns="kind", values="path", aggfunc="size", fill_value=0)[order]
    share = tab.div(tab.sum(axis=1), axis=0)
    share = share.sort_values(order[0])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    left = np.zeros(len(share))
    for col, color in zip(order, SLOT):
        ax.barh(range(len(share)), share[col], left=left, height=0.62, color=color,
                edgecolor="white", linewidth=1.5, label=col)
        for i, v in enumerate(share[col]):
            if v >= 0.08:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color=INK)
        left += share[col].to_numpy()
    ax.set_yticks(range(len(share)), [f"{short(l)} (n={tab.loc[l].sum()})" for l in share.index])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    style_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3, frameon=False, fontsize=8)
    ax.set_title("Tomato Pakistan 'raw' images: likely origin by file name, per class", loc="left")
    fig.savefig(OUT / "tomato_pk_provenance.png")
    plt.close(fig)


def image_sizes(used: pd.DataFrame):
    crops = ["tomato", "maize", "cotton"]
    rows = [(c, l) for c in crops for l in sorted(used[used.crop == c].label.unique())]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(rows) + 1.2))
    rng = np.random.default_rng(0)
    for i, (crop, lab) in enumerate(rows):
        sub = used[used.label == lab]
        for src, s in sub.groupby("source_dataset"):
            long_side = np.maximum(s.width, s.height)
            ax.scatter(long_side, i + rng.uniform(-0.25, 0.25, len(s)), s=8, alpha=0.45,
                       color=SOURCE_COLOR[src], edgecolors="none",
                       label=SOURCE_NAME[src] if i == 0 or src not in {h for h in ax.get_legend_handles_labels()[1]} else None)
    ax.set_xscale("log")
    ax.set_xticks([200, 500, 1000, 2000, 5000], ["200", "500", "1000", "2000", "5000"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(len(rows)), [f"{c}: {short(l)}" for c, l in rows])
    ax.invert_yaxis()
    style_axis(ax)
    ax.axvline(224, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(224, -0.9, " 224 px model input", fontsize=8, color=INK2)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    leg = ax.legend(uniq.values(), uniq.keys(), loc="lower right", frameon=False, markerscale=2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ax.set_xlabel("Image long side (pixels, log scale)")
    ax.set_title("Image resolution per label and source", loc="left")
    fig.savefig(OUT / "image_size_by_label.png")
    plt.close(fig)


def thumb(path: Path, size=160) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))
        return np.asarray(im)


def sample_grids(used: pd.DataFrame, per_label: int = 6, seed: int = 0):
    for crop in ["tomato", "maize", "cotton"]:
        sub = used[(used.crop == crop) & (used.split == "train")]
        labels = sorted(sub.label.unique())
        fig, axes = plt.subplots(len(labels), per_label, figsize=(per_label * 1.25, len(labels) * 1.35))
        for r, lab in enumerate(labels):
            pick = sub[sub.label == lab].drop_duplicates("group_id")
            pick = pick.sample(min(per_label, len(pick)), random_state=seed)
            for c in range(per_label):
                ax = axes[r, c]
                ax.axis("off")
                if c < len(pick):
                    row = pick.iloc[c]
                    ax.imshow(thumb(PROJECT / row.path))
                    ax.set_title({"tomato_pk": "TPK", "plantcity": "PC", "cotton_pb": "CPB"}[row.source_dataset],
                                 fontsize=6, color=INK2, pad=1, fontweight="normal")
            axes[r, 0].text(-0.08, 0.5, short(lab), transform=axes[r, 0].transAxes, ha="right",
                            va="center", fontsize=8, color=INK)
        fig.suptitle(f"{crop.capitalize()}: random training samples per label "
                     f"(TPK = Tomato Pakistan, PC = PlantCity, CPB = Cotton S. Punjab)",
                     fontsize=9, x=0.02, ha="left", color=INK, y=1 - 0.05 / fig.get_figheight())
        fig.subplots_adjust(wspace=0.04, hspace=0.18, left=0.2, top=1 - 0.45 / fig.get_figheight())
        fig.savefig(OUT / f"samples_{crop}.png")
        plt.close(fig)


def wheat_samples(m: pd.DataFrame, n: int = 4):
    w = m[(m.crop == "wheat") & (m.split.isin(SPLITS))].sample(n, random_state=1)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.6, 2.6))
    for ax, (_, row) in zip(axes, w.iterrows()):
        with Image.open(PROJECT / row.path) as im:
            im.draft("RGB", (800, 800))
            img = np.asarray(im.convert("RGB").resize((512, 512)))
        with Image.open(PROJECT / row.mask_path) as mk:
            full = np.asarray(mk.convert("L")) > 127
            frac = full.mean()  # measured at full resolution; thin streaks vanish when downsampled
            mask = np.asarray(mk.convert("L").resize((512, 512), Image.BOX)) > 0
        ax.imshow(img)
        ax.contour(mask, levels=[0.5], colors=[SLOT[1]], linewidths=0.8)
        ax.set_title(f"{Path(row.path).name}: rust {frac:.2%} of pixels", fontsize=7, color=INK2)
        ax.axis("off")
    fig.suptitle("NWRD wheat stripe rust: images with rust mask outlined (orange)", fontsize=9,
                 x=0.01, ha="left", color=INK)
    fig.savefig(OUT / "samples_wheat.png")
    plt.close(fig)


def summary_tables(m: pd.DataFrame, used: pd.DataFrame):
    s = (used.groupby(["crop", "label"])
             .agg(images=("path", "size"), unique_groups=("group_id", "nunique"),
                  sources=("source_dataset", lambda x: ", ".join(sorted(x.unique()))),
                  median_long_side=("width", lambda x: int(np.median(np.maximum(x, used.loc[x.index, "height"]))))))
    for sp in SPLITS:
        s[f"{sp}_images"] = used[used.split == sp].groupby(["crop", "label"]).size()
    s = s.fillna(0).astype({f"{sp}_images": int for sp in SPLITS})
    s.to_csv(OUT / "eda_summary.csv")
    lines = ["Per-crop totals (classification, after exclusions):"]
    for crop, g in s.groupby(level=0):
        lines.append(f"  {crop:7s} labels={len(g):2d} images={g.images.sum():5d} groups={g.unique_groups.sum():5d} "
                     f"imbalance(max/min images)={g.images.max() / g.images.min():.1f}")
    lines += ["", f"Out-of-scope (PlantCity other crops) images: {int((m.split == 'ood').sum())}",
              f"Excluded images: {int((m.split == 'excluded').sum())}",
              "", s.to_string()]
    (OUT / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(PROJECT / "data" / "processed" / "manifest.csv", keep_default_na=False)
    used = m[m.split.isin(SPLITS) & (m.action == "keep")].copy()
    class_distribution(used)
    provenance(m)
    image_sizes(used)
    sample_grids(used)
    wheat_samples(m)
    summary_tables(m, used)
    print(f"\nFigures saved to {OUT}")


if __name__ == "__main__":
    main()
