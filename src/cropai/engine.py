"""Training loop and evaluation."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MEAN, STD, TrainConfig
from .data import eval_loader, make_loaders
from .losses import build_loss
from .models import build_model, count_params
from .reporting import append_result, metrics_from, save_curves, save_eval_outputs


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_trainable(module: nn.Module, trainable: bool):
    for p in module.parameters():
        p.requires_grad = trainable


def freeze_bn_stats(module: nn.Module):
    """While the backbone is frozen keep its BatchNorm running statistics fixed too."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def make_optimizer(cfg: TrainConfig, model, backbone, head):
    if cfg.model == "cnn":
        groups = [{"params": model.parameters(), "lr": cfg.lr}]
    else:
        groups = [{"params": head.parameters(), "lr": cfg.lr},
                  {"params": backbone.parameters(), "lr": cfg.lr * cfg.backbone_lr_mult}]
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def make_scheduler(opt, epochs: int, steps_per_epoch: int):
    """1 warm-up epoch (linear), then cosine decay to zero, stepped every batch."""
    total, warm = epochs * steps_per_epoch, steps_per_epoch
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))


def train_one_epoch(model, loader, criterion, opt, sched, scaler, device, amp: bool):
    model_loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = criterion(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        model_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        seen += len(y)
    return model_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader, device, amp: bool = True):
    """Returns (softmax probabilities, true labels, mean unweighted cross-entropy)."""
    model.eval()
    probs, ys, total = [], [], 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x).float()
        total += F.cross_entropy(logits, y, reduction="sum").item()
        probs.append(logits.softmax(1).cpu())
        ys.append(y.cpu())
    probs, ys = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    return probs, ys, total / max(len(ys), 1)


def train(cfg: TrainConfig, verbose: bool = True) -> dict:
    """Train one model on one crop. Model selection uses validation macro-F1 only.
    Returns a summary dict (also appended to runs/results.csv unless smoke=True)."""
    cfg = cfg.resolved()
    seed_everything(cfg.seed)
    device = get_device()
    amp = cfg.amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    train_dl, val_dl, classes, tr_y = make_loaders(cfg, device)
    model, backbone, head = build_model(cfg.model, len(classes), cfg.pretrained)
    model = model.to(device).to(memory_format=torch.channels_last)
    n_params = count_params(model)
    criterion = build_loss(cfg.loss, tr_y, len(classes), cfg.label_smoothing).to(device)
    opt = make_optimizer(cfg, model, backbone, head)
    sched = make_scheduler(opt, cfg.epochs, len(train_dl))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {**cfg.to_dict(), "run_name": cfg.run_name, "classes": classes, "n_train": len(tr_y),
            "n_val": len(val_dl.dataset), "params": n_params, "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
            "mean": MEAN, "std": STD, "eval_resize": int(round(cfg.img_size * 1.14)), "torch": torch.__version__}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"[{cfg.crop} / {cfg.run_name}] {len(classes)} classes | train {len(tr_y)} | "
              f"val {len(val_dl.dataset)} | {n_params / 1e6:.2f}M params | {meta['gpu'] or device}")

    best, best_epoch, bad, hist = -1.0, 0, 0, []
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        frozen = epoch <= cfg.freeze_epochs
        if cfg.model != "cnn":
            set_trainable(backbone, not frozen)
        model.train()
        if frozen:
            freeze_bn_stats(backbone)
        te = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_dl, criterion, opt, sched, scaler, device, amp)
        probs, yv, vloss = predict(model, val_dl, device, amp)
        vm = metrics_from(yv, probs.argmax(1), vloss)
        hist.append({"epoch": epoch, "frozen_backbone": frozen, "lr": opt.param_groups[0]["lr"],
                     "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": vloss,
                     "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"],
                     "val_bal_acc": vm["balanced_accuracy"], "seconds": time.time() - te})
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)

        improved = vm["macro_f1"] > best + 1e-4
        if improved:
            best, best_epoch, bad = vm["macro_f1"], epoch, 0
            torch.save({"model": model.state_dict(), "model_name": cfg.model, "classes": classes,
                        "img_size": cfg.img_size, "mean": MEAN, "std": STD, "epoch": epoch,
                        "val_macro_f1": best, "config": meta}, run_dir / "best.pt")
        else:
            bad += 1
        if verbose:
            print(f"ep {epoch:3d}{' [frozen]' if frozen else '         '} train loss {tr_loss:.4f} acc {tr_acc:.3f}"
                  f" | val loss {vloss:.4f} acc {vm['accuracy']:.3f} F1 {vm['macro_f1']:.3f}"
                  f" {'*' if improved else ' '} | {hist[-1]['seconds']:.0f}s")
        if bad >= cfg.patience and epoch > cfg.freeze_epochs:
            if verbose:
                print(f"early stop: no val macro-F1 gain for {cfg.patience} epochs")
            break

    train_time = time.time() - t0
    save_curves(run_dir, pd.DataFrame(hist))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=False)["model"])
    probs, yv, vloss = predict(model, val_dl, device, amp)
    met, report = save_eval_outputs(run_dir, "val", classes, yv, probs, vloss)
    if verbose:
        print(f"\nbest epoch {best_epoch}: val macro-F1 {met['macro_f1']:.4f}, acc {met['accuracy']:.4f}\n{report}")

    summary = {"crop": cfg.crop, "model": cfg.model, "run": cfg.run_name, "seed": cfg.seed, "lr": cfg.lr,
               "aug": cfg.aug, "loss": cfg.loss, "sampler": cfg.sampler, "img_size": cfg.img_size,
               "params_M": round(n_params / 1e6, 3), "best_epoch": best_epoch, "epochs_run": len(hist),
               "train_minutes": round(train_time / 60, 2), "val_macro_f1": round(met["macro_f1"], 4),
               "val_acc": round(met["accuracy"], 4), "val_bal_acc": round(met["balanced_accuracy"], 4),
               "run_dir": str(run_dir)}
    if not cfg.smoke:
        append_result(summary)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def evaluate(checkpoint: str | Path, split: str = "val", workers: int = 4) -> dict:
    """Evaluate a saved best.pt on one split. Use split='test' ONCE, for the model selected per crop."""
    device = get_device()
    checkpoint = Path(checkpoint)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    crop = ckpt["config"]["crop"]
    loader, classes = eval_loader(crop, split, ckpt["img_size"], workers)
    assert classes == ckpt["classes"], "class list changed since this model was trained"
    model, _, _ = build_model(ckpt["model_name"], len(classes), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).to(memory_format=torch.channels_last)
    probs, y, loss = predict(model, loader, device)
    met, report = save_eval_outputs(checkpoint.parent, split, classes, y, probs, loss)
    np.save(checkpoint.parent / f"{split}_probs.npy", probs)
    print(f"{crop} / {checkpoint.parent.name} on {split}: macro-F1 {met['macro_f1']:.4f} "
          f"acc {met['accuracy']:.4f} bal-acc {met['balanced_accuracy']:.4f}\n{report}")
    return met
