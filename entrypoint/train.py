"""
Training entry point.

Usage:
    python -m entrypoint.train --backbone efficientnet_b0 --epochs 5 --batch-size 32

Logs per-epoch metrics to MLflow via src/tracking.init_tracking().
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, WeightedRandomSampler
import random
import subprocess


# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import build_model
from src.tracking import init_tracking
from src.classes import CLASS_NAMES
from src.data.dataset import SkinLesionDataset
from src.data.transforms import (
    get_eval_transforms,
    get_train_transforms,
    get_train_transforms_aggressive,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="efficientnet_b0",
                   choices=["efficientnet_b0", "resnet50"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image-root", default=None, help="folder the CSV paths are relative to (default: repo root)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data/splits")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--run-name", default=None,
                   help="MLflow run name (default: <backbone>-seed<seed>)")
    p.add_argument("--clinical-oversample", type=float, default=1.0,
                   help="draw clinical-photo images of classes that also have dermoscopy "
                        "images this many times more often (1 = off, 3 is a good start)")
    p.add_argument("--tiebreak-eps", type=float, default=0.005,
                   help="epochs whose val macro-F1 is within this of the best count as tied; "
                        "among tied epochs the lowest val loss is saved")
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        # Drop corrupt-image sentinels (label -1)
        mask = labels >= 0
        if mask.sum() == 0:
            continue
        imgs, labels = imgs[mask].to(device), labels[mask].to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += imgs.size(0)

    return total_loss / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    ys, ps = [], []
    for imgs, labels in loader:
        mask = labels >= 0
        if mask.sum() == 0:
            continue
        imgs, labels = imgs[mask].to(device), labels[mask].to(device)
        logits = model(imgs)
        total_loss += criterion(logits, labels).item() * imgs.size(0)
        n += imgs.size(0)
        ys += labels.cpu().tolist()
        ps += logits.argmax(1).cpu().tolist()
    acc = float(np.mean(np.array(ys) == np.array(ps)))
    macro_f1 = float(f1_score(ys, ps, average="macro"))
    recalls = recall_score(ys, ps, average=None,
                           labels=list(range(len(CLASS_NAMES))), zero_division=0)
    return total_loss / max(n, 1), acc, macro_f1, recalls

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_ds = SkinLesionDataset(
        os.path.join(args.data_dir, "train.csv"),
        transform=get_train_transforms(224),
        transform_overrides={"vitiligo": get_train_transforms_aggressive(224)},
        root=args.image_root,
    )
    val_ds = SkinLesionDataset(
        os.path.join(args.data_dir, "val.csv"),
        transform=get_eval_transforms(224),
        root=args.image_root,
    )

    # Sampling weights. Classes that exist as BOTH dermoscopy and clinical photos
    # (melanoma, nevus, bcc, seborrheic keratosis) have far fewer clinical images,
    # so the model can learn "clinical photo -> acne/eczema/vitiligo". Drawing the
    # clinical ones more often breaks that shortcut.
    df = train_ds.df
    sample_w = np.ones(len(df), dtype=np.float64)
    sampler = None
    if args.clinical_oversample > 1.0 and "domain" in df.columns:
        n_dom = df.groupby("class")["domain"].nunique()
        mixed = set(n_dom[n_dom > 1].index)
        boost = ((df["domain"] == "clinical") & df["class"].isin(mixed)).to_numpy()
        sample_w[boost] = args.clinical_oversample
        gen = torch.Generator().manual_seed(args.seed)
        sampler = WeightedRandomSampler(sample_w, num_samples=len(df),
                                        replacement=True, generator=gen)
        print(f"Clinical oversampling x{args.clinical_oversample:g} on classes "
              f"{sorted(mixed)}: {int(boost.sum())} images boosted")

    # class weights from the TRAIN distribution the model actually sees
    # (effective counts = sum of sampling weights per class)
    eff = pd.Series(sample_w).groupby(df["class"].to_numpy()).sum()
    weights = torch.tensor(
        [eff.sum() / (len(CLASS_NAMES) * eff[c]) for c in CLASS_NAMES],
        dtype=torch.float32,
    ).to(device)

    pin = device == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=sampler is None, sampler=sampler,
                              num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)

    model = build_model(args.backbone, num_classes=len(CLASS_NAMES),
                        pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    import mlflow
    init_tracking()
    mlflow.start_run(run_name=args.run_name or f"{args.backbone}-seed{args.seed}")

    def _run(cmd):
        try:
            return subprocess.check_output(cmd, text=True).strip()
        except Exception:
            return "unknown"
        
    mlflow.set_tags({
        "git_commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    })
    mlflow.log_text(_run([sys.executable, "-m", "pip", "freeze"]), "pip_freeze.txt")
    mlflow.log_params({
        "backbone": args.backbone, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "optimizer": "adamw",
        "scheduler": "cosine", "class_weighted": True, "pretrained": True,
        "seed": args.seed, "num_classes": len(CLASS_NAMES),
        "data_dir": args.data_dir, "clinical_oversample": args.clinical_oversample,
        "tiebreak_eps": args.tiebreak_eps,
    })

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_f1, best_loss, max_f1 = -1.0, float("inf"), -1.0
    best_path = os.path.join(args.checkpoint_dir, f"{args.backbone}_best.pt")
    mel = CLASS_NAMES.index("melanoma")

    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            vl_loss, vl_acc, vl_f1, rec = evaluate(model, val_loader, criterion, device)
            scheduler.step()
            print(f"Epoch {epoch}/{args.epochs}  train_loss={tr_loss:.4f} "
                  f"train_acc={tr_acc:.4f}  val_loss={vl_loss:.4f} val_acc={vl_acc:.4f} "
                  f"val_macroF1={vl_f1:.4f} mel_recall={rec[mel]:.3f}  ({time.time()-t0:.0f}s)")
            mlflow.log_metrics({
                "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": vl_loss, "val_acc": vl_acc, "val_macro_f1": vl_f1,
                **{f"recall_{c}": float(r) for c, r in zip(CLASS_NAMES, rec)},
            }, step=epoch)
            # Save when this epoch is within eps of the best macro-F1 seen so far AND
            # either has a lower val loss than the saved one or the saved one has
            # fallen out of that near-best band. Avoids picking on 0.001 F1 noise.
            max_f1 = max(max_f1, vl_f1)
            near_best = vl_f1 >= max_f1 - args.tiebreak_eps
            if near_best and (vl_loss < best_loss or best_f1 < max_f1 - args.tiebreak_eps):
                best_f1, best_loss = vl_f1, vl_loss
                torch.save({"state_dict": model.state_dict(), "classes": CLASS_NAMES,
                            "backbone": args.backbone, "img_size": 224}, best_path)
    finally:
        if os.path.exists(best_path):
            mlflow.log_artifact(best_path)
        mlflow.end_run()

    print(f"Saved checkpoint: val macro-F1 {best_f1:.4f}, val loss {best_loss:.4f} "
          f"(best epoch macro-F1 seen: {max_f1:.4f})")
    print(f"Checkpoint saved: {best_path}")


if __name__ == "__main__":
    main()