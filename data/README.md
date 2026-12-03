# Data folder

`raw/` holds the four datasets **exactly as published** (only the wrapper folders were renamed).
Never edit, delete or resize files inside `raw/`. Everything derived (manifests, splits, resized
copies) goes in `data/processed/` and is produced by scripts in `scripts/`.

```
data/
  raw/
    tomato_pk/        Tomato Leaf Disease Dataset, Pakistan (Mendeley, v2)
      Dataset (raw)/      830 original field photos, 6 class folders      <- USED
      Augmented Dataset/  7,200 augmented copies, publisher train/val/test <- NOT USED (leakage evidence only)
      README.md, License.txt, Dataset_Description.pdf
    cotton_pb/        Cotton Crop Diseases Dataset, Southern Punjab (Zenodo)
      train/ val/ test/   9 class folders each, 2,398 images total     <- USED, re-split by us
    plantcity/        PlantCity multi-crop leaves, Pakistan (Mendeley, v3)
      archives/test.zip   10,667 ORIGINAL images, 52 classes (despite the name "test")
      archives/train.zip  41,606 AUGMENTED copies of those originals -> NOT extracted, NOT used
      originals/          test.zip extracted, 52 class folders           <- USED (Corn + tomato)
    nwrd/             NUST Wheat Rust Disease (Zenodo)
      train/images, train/masks   90 + 90
      test/images,  test/masks    10 + 10                                 <- optional wheat extension
  processed/          (generated) manifest.csv, label_map.csv, splits
```

## Sources and licences (all CC BY 4.0 — keep attribution)

| id | Dataset | Version / link | Downloaded |
|---|---|---|---|
| tomato_pk | Malik, Ali & Ali — Tomato Leaf Disease Classification Dataset in Pakistan | v2, https://doi.org/10.17632/3mbnb82mxd.2 | 2026-12-03 |
| cotton_pb | Shifa et al. — Cotton Crop Diseases Dataset (Southern Punjab) | https://doi.org/10.5281/zenodo.17011709 | 2026-12-03 |
| plantcity | Khan et al. — PlantCity (Data in Brief 63, 112130) | v3, https://data.mendeley.com/datasets/w8kh2xkspx/3 | 2026-12-03 |
| nwrd | Anwar et al. — NUST Wheat Rust Disease (Sensors 23(15) 6942) | https://zenodo.org/records/21672928 | 2026-12-03 |

PlantCity archive SHA-256 values are in `outputs/audit/archive_checksums.csv`. Tomato, cotton and
NWRD were extracted before download checksums could be taken; their per-file MD5s are in
`outputs/audit/<id>_files.csv`.

## Audit results (scripts/audit_dataset.py, 2026-12-03; full reports in outputs/audit/)

All 21,895 image files opened without error. A "group" is a set of exact duplicates (MD5) or near
duplicates (perceptual hash, Hamming distance ≤ 6, flips and 90° rotations included). Every group must
stay inside a single split.

| Dataset (used part) | Images | Unique groups | Classes | Cross-class duplicates (label conflicts) |
|---|---|---|---|---|
| tomato_pk `Dataset (raw)` | 830 | 774 | 6 (80–195 per class) | 6 groups |
| cotton_pb (all splits) | 2,398 | 2,361 | 9 (3–918 per class) | 2 groups |
| plantcity originals | 10,667 | 8,118 | 52 | 5 groups |
| — Corn (maize) only | 465 | 370 | 4 (83–142) | 0 |
| — tomato only | 3,369 | 1,212 | 11 (89–413) | 4 (verticillium wilt = late blight copies) |
| nwrd images | 100 | 91 | 1 (+ masks) | – |

## Findings that change how the data is used

1. **Tomato "7,200 images" are augmented.** Only 830 are original. In the publisher's split, **41% of test
   images and 40% of val images have a near copy in train**, so we use `Dataset (raw)` only and split it ourselves.
2. **Tomato "raw" is not all Pakistani field photos.** File names and sizes point to mixed sources:
   phone photos (`IMG_2025…`, WhatsApp `IMG-2024…-WA…`), Roboflow exports (`.rf.`), web downloads
   (`tomato-septoria-leaf-spot-600.jpg`, `unnamed.jpg`), and 100 images at 227×227. The mix differs by class:
   Leaf Mold is 80% phone or WhatsApp images, while Late Blight and Septoria are only about 10% phone-named and
   about 35% web or Roboflow (see `outputs/eda/tomato_pk_provenance.png`). A model could learn image source
   or size instead of disease, so flag this as a limitation and check it with Grad-CAM.
3. **PlantCity `train.zip` is augmentations of `test.zip`.** The counts are 10,667 + 41,606 = 52,273, the
   paper's total, and in a sample about 80% of train images matched an original by perceptual hash. We use
   the originals only.
4. **PlantCity's tomato "originals" are themselves partly augmented.** The 3,369 images form 1,212 groups,
   for example Septoria with 341 images in 89 groups. The group-aware split handles this, but the real sample
   size is the group count.
5. **Cotton:** "red anti" is **one image copied into train, val and test**, and that image also appears as a
   "Healthy cotton plant" test image, so the class is dropped. Thrips (14), Mealybug (30), Bollworm (38) and
   Fusarium (39) are small web-sized images of about 260×190 px. The publisher's test set (1836×4080 phone
   photos) differs from its train set (about 690×690). We re-split all cotton images ourselves.
6. **PlantCity has no cotton or wheat.** It covers maize ("Corn", 4 classes) and 11 tomato classes,
   plus 10 other crops that can serve as out-of-scope images for rejection testing.
7. **NWRD:** 9 near-duplicate pairs, 2 of which cross the publisher's train/test split. Images are about
   4600×4000, and rust covers only **0.03–3% of pixels (median 0.35%)**. Tiling must over-sample tiles that
   contain rust, and segmentation needs a Dice or focal loss.
8. **Background and resolution shortcuts (EDA sample grids).** Every PlantCity *maize holcus leaf spot*
   image is a picked leaf on white paper, while the other maize classes are field shots. Cotton pest classes
   (bollworm, mealybug, Fusarium) are about 260 px web images, some of them infographics or watermarked stock
   photos, while healthy and diseased cotton are about 690 px field photos. These classes may be "easy" for the
   wrong reason, so report per-class results with this caveat and inspect them with Grad-CAM.

## Processed data (generated: do not edit by hand)

| File | Made by | Content |
|---|---|---|
| `data/label_map.csv` | hand-edited | original class → `crop__condition` label, keep/drop/ood/segmentation |
| `data/processed/manifest.csv` | `scripts/build_manifest.py` | one row per image: path, crop, label, **split**, group_id, drop_reason, size, md5, mask_path |
| `data/processed/split_summary.csv` | same | images and unique groups per label × split |
| `data/final/<crop>/<split>/<label>/` | `scripts/export_dataset.py` | copies of the final images as plain folders, plus `data/final/manifest.csv` |
| `outputs/eda/*` | `scripts/eda.py` | class distribution, provenance, resolution, sample grids, summary tables |

Rebuild everything:
```
python -I scripts/audit_dataset.py --root "<dataset folder>" --name <id>   # once per dataset
python -I scripts/build_manifest.py        # seed 42, min 30 unique groups per label
python -I scripts/eda.py
```

**Split rules:** per crop, 70/15/15 by images, stratified by label × source. Every duplicate or
near-duplicate group sits entirely inside one split (the script checks this). Groups whose copies carried
different labels (47 images) were excluded. PlantCity's 6,833 other-crop images are `split = ood`, kept
for testing rejection of unsupported images.

**Final classification scope:** tomato 10 labels / 4,057 images, maize 4 / 457, cotton 5 / 2,379; wheat
is 100 segmentation images.
