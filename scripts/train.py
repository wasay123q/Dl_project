"""Command-line entry point. All logic lives in src/cropai; the notebook uses the same code.

  python -I scripts/train.py --crop maize --model mobilenet_v3 --smoke
  python -I scripts/train.py --crop tomato --model cnn
  python -I scripts/train.py --crop cotton --model efficientnet_b0 --loss weighted_ce
  python -I scripts/train.py --evaluate runs/tomato/<run>/best.pt --split test     # once, chosen model only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cropai import CROPS, MODEL_NAMES, TrainConfig, evaluate, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crop", choices=CROPS)
    ap.add_argument("--model", choices=MODEL_NAMES, default="mobilenet_v3")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--freeze-epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--aug", choices=["none", "light", "strong"], default="light")
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="ce")
    ap.add_argument("--sampler", choices=["none", "balanced"], default="none")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--name")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--evaluate", help="path to best.pt: evaluate instead of training")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()

    if a.evaluate:
        evaluate(a.evaluate, a.split, a.workers)
        return
    if not a.crop:
        ap.error("--crop is required for training")
    fields = {k: v for k, v in vars(a).items() if k not in ("evaluate", "split")}
    train(TrainConfig(**fields))


if __name__ == "__main__":  # required on Windows for DataLoader worker processes
    main()
