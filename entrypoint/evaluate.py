"""
Evaluate a trained checkpoint on the validation or test split.

Usage (from the repo root):

    # 1) sanity check: should reproduce the val macro-F1 printed at the end of training
    python -m entrypoint.evaluate --checkpoint checkpoints/efficientnet_b0_best.pt --split val

    # 2) FINAL numbers, once per final model (do not tune on the test set)
    python -m entrypoint.evaluate --checkpoint checkpoints/efficientnet_b0_best.pt \
        --split test --tencrop --out-dir reports/test --log-mlflow

On Kaggle / Colab with the packed images:
    --data-dir data/splits_packed --image-root /tmp/skin

What it writes to --out-dir:
    metrics.json            headline numbers (accuracy, macro-F1, melanoma recall, ECE, ...)
    per_class.csv           precision / recall / F1 / false-positive rate per class
    confusion_matrix.csv    raw counts
    confusion_matrix.png    counts and row-normalised
    per_source.csv          recall per (source, class): shows dataset shortcuts
    per_domain.csv          recall per (domain, class) with 95% intervals (if a domain column exists)
    threshold_sweep.csv     what happens if low-confidence predictions are rejected
    threshold_sweep.png     coverage vs accuracy / precision
    predictions.csv         one row per image: true, predicted, confidence, all probabilities
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import transforms  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.classes import CLASS_NAMES  # noqa: E402
from src.data.dataset import SkinLesionDataset  # noqa: E402
from src.data.transforms import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_transforms,
)
from src.model import build_model  # noqa: E402

THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99]


class TenCropNormalize:
    """Resize, take the 4 corners + centre (and their flips), normalise.
    Returns a tensor of shape (10, 3, H, W). A class (not a lambda) so it can be
    pickled by DataLoader workers on Windows."""

    def __init__(self, img_size=224):
        self.resize = transforms.Resize(int(img_size * 1.14))
        self.crop = transforms.TenCrop(img_size)
        self.norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, img):
        crops = self.crop(self.resize(img))
        return torch.stack(
            [self.norm(transforms.functional.to_tensor(c)) for c in crops]
        )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="default is val on purpose: use test only for final numbers")
    p.add_argument("--data-dir", default="data/splits")
    p.add_argument("--image-root", default=None,
                   help="folder the CSV paths are relative to (default: repo root)")
    p.add_argument("--tencrop", action="store_true",
                   help="average predictions over 10 crops (slower, usually a bit better)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--out-dir", default=None, help="default: reports/<split>")
    p.add_argument("--log-mlflow", action="store_true",
                   help="also log metrics and files to MLflow (DagsHub if env vars are set)")
    return p.parse_args()


def load_checkpoint(path, device):
    ck = torch.load(path, map_location="cpu")
    if isinstance(ck, dict) and "state_dict" in ck:
        classes = ck.get("classes", CLASS_NAMES)
        backbone = ck.get("backbone", "efficientnet_b0")
        state = ck["state_dict"]
    else:  # a bare state_dict from an older run
        classes, backbone, state = CLASS_NAMES, "efficientnet_b0", ck
    if list(classes) != list(CLASS_NAMES):
        raise SystemExit(f"Class order in checkpoint {list(classes)} does not match "
                         f"src.classes.CLASS_NAMES {CLASS_NAMES}")
    model = build_model(backbone, num_classes=len(classes), pretrained=False)
    model.load_state_dict(state)
    return model.to(device).eval(), backbone


@torch.no_grad()
def predict(model, loader, device, tencrop):
    """Returns probs (N, C), labels (N,), and the row index of each kept sample."""
    all_probs, all_labels, all_idx = [], [], []
    offset = 0
    for imgs, labels in loader:
        n = len(labels)
        idx = torch.arange(offset, offset + n)
        offset += n
        keep = labels >= 0  # -1 marks an unreadable image; skip but count below
        if keep.sum() == 0:
            continue
        imgs, labels, idx = imgs[keep], labels[keep], idx[keep]
        imgs = imgs.to(device)
        if tencrop:
            b, k = imgs.shape[:2]
            logits = model(imgs.flatten(0, 1))
            probs = logits.softmax(1).view(b, k, -1).mean(1)
        else:
            probs = model(imgs).softmax(1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
        all_idx.append(idx.numpy())
    return (np.concatenate(all_probs), np.concatenate(all_labels),
            np.concatenate(all_idx), offset)


def expected_calibration_error(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)



def wilson_ci(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n (honest about small test sets)."""
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def per_class_table(y, pred, classes):
    labels = list(range(len(classes)))
    cm = confusion_matrix(y, pred, labels=labels)
    p, r, f, s = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0)
    total = cm.sum()
    rows = []
    for i, name in enumerate(classes):
        fp = cm[:, i].sum() - cm[i, i]
        tn = total - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        rows.append({
            "class": name, "precision": p[i], "recall": r[i], "f1": f[i],
            "support": int(s[i]), "false_positives": int(fp),
            "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        })
    return pd.DataFrame(rows), cm


def plot_confusion(cm, classes, path):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, data, title, fmt in ((axes[0], cm, "Counts", "d"),
                                 (axes[1], norm, "Row-normalised (recall)", ".2f")):
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(len(classes)):
            for j in range(len(classes)):
                v = data[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        color="white" if v > data.max() / 2 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def threshold_sweep(probs, y, classes):
    conf = probs.max(1)
    pred = probs.argmax(1)
    mel = classes.index("melanoma") if "melanoma" in classes else None
    rows = []
    for t in THRESHOLDS:
        acc_mask = conf >= t
        n_acc = int(acc_mask.sum())
        row = {"threshold": t, "coverage": n_acc / len(y), "n_accepted": n_acc}
        if n_acc:
            row["accuracy_on_accepted"] = float((pred[acc_mask] == y[acc_mask]).mean())
            row["macro_precision_on_accepted"] = float(precision_recall_fscore_support(
                y[acc_mask], pred[acc_mask], labels=list(range(len(classes))),
                average="macro", zero_division=0)[0])
        else:
            row["accuracy_on_accepted"] = row["macro_precision_on_accepted"] = float("nan")
        if mel is not None:
            is_mel = y == mel
            hit = (pred == mel) & is_mel & acc_mask
            predicted_mel = (pred == mel) & acc_mask
            row["melanoma_recall"] = float(hit.sum() / max(is_mel.sum(), 1))
            row["melanoma_precision"] = (float(hit.sum() / predicted_mel.sum())
                                         if predicted_mel.sum() else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def plot_sweep(df, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["coverage"], df["accuracy_on_accepted"], "o-", label="accuracy on accepted")
    ax.plot(df["coverage"], df["macro_precision_on_accepted"], "s-",
            label="macro precision on accepted")
    if "melanoma_recall" in df:
        ax.plot(df["coverage"], df["melanoma_recall"], "^-",
                label="melanoma recall (rejected = missed)")
    ax.set_xlabel("Coverage (fraction of images the model answers)")
    ax.set_ylabel("Score")
    ax.set_title("Rejecting low-confidence predictions")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = args.out_dir or os.path.join("reports", args.split)
    os.makedirs(out_dir, exist_ok=True)
    if args.split == "test":
        print("NOTE: test split. Report these numbers once per final model and do not "
              "use them to choose hyper-parameters or checkpoints.")

    model, backbone = load_checkpoint(args.checkpoint, device)
    tf = TenCropNormalize(224) if args.tencrop else get_eval_transforms(224)
    ds = SkinLesionDataset(os.path.join(args.data_dir, f"{args.split}.csv"),
                           transform=tf, root=args.image_root)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device == "cuda"))
    print(f"Device: {device} | backbone: {backbone} | split: {args.split} "
          f"({len(ds)} rows) | tencrop: {args.tencrop}")

    probs, y, idx, n_total = predict(model, loader, device, args.tencrop)
    unreadable = n_total - len(y)
    if unreadable:
        print(f"WARNING: {unreadable} image(s) could not be read and were skipped.")
    pred = probs.argmax(1)
    conf = probs.max(1)
    meta = ds.df.iloc[idx].reset_index(drop=True)

    table, cm = per_class_table(y, pred, CLASS_NAMES)
    acc = float((pred == y).mean())
    macro_f1 = float(f1_score(y, pred, average="macro"))
    mel = CLASS_NAMES.index("melanoma")
    metrics = {
        "split": args.split, "n_images": int(len(y)), "unreadable": int(unreadable),
        "tencrop": bool(args.tencrop), "backbone": backbone,
        "accuracy": acc, "macro_f1": macro_f1,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "melanoma_recall": float(table.loc[mel, "recall"]),
        "melanoma_precision": float(table.loc[mel, "precision"]),
        "macro_false_positive_rate": float(table["false_positive_rate"].mean()),
        "ece": expected_calibration_error(conf, (pred == y).astype(float)),
    }

    table.to_csv(os.path.join(out_dir, "per_class.csv"), index=False)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        os.path.join(out_dir, "confusion_matrix.csv"))
    plot_confusion(cm, CLASS_NAMES, os.path.join(out_dir, "confusion_matrix.png"))

    # per-source recall: a big gap between sources of the same class = dataset shortcut
    if "source" in meta.columns:
        meta = meta.assign(pred=pred, true=y, correct=(pred == y))
        src = (meta.groupby(["source", "class"])
               .agg(n=("correct", "size"), correct=("correct", "sum"),
                    recall=("correct", "mean")).reset_index())
        src.to_csv(os.path.join(out_dir, "per_source.csv"), index=False)
        print("\nAccuracy per source:")
        print(meta.groupby("source")["correct"].agg(["size", "mean"])
              .rename(columns={"size": "n", "mean": "accuracy"}).round(4).to_string())

    # per-domain recall (dermoscopy vs clinical photo) with 95% intervals
    if "domain" in meta.columns:
        meta = meta.assign(pred=pred, true=y, correct=(pred == y))
        rows = []
        for (dom, cls), g in meta.groupby(["domain", "class"]):
            n, k = len(g), int(g["correct"].sum())
            lo, hi = wilson_ci(k, n)
            rows.append({"domain": dom, "class": cls, "n": n, "correct": k,
                         "recall": k / n, "ci95_low": lo, "ci95_high": hi})
        dom_df = pd.DataFrame(rows)
        dom_df.to_csv(os.path.join(out_dir, "per_domain.csv"), index=False)
        print("\nRecall per domain and class (95% Wilson interval):")
        print(dom_df.round(3).to_string(index=False))
        for dom, g in meta.groupby("domain"):
            metrics[f"accuracy_{dom}"] = float(g["correct"].mean())
        print("\nAccuracy per domain:")
        print(meta.groupby("domain")["correct"].agg(["size", "mean"])
              .rename(columns={"size": "n", "mean": "accuracy"}).round(4).to_string())

    sweep = threshold_sweep(probs, y, CLASS_NAMES)
    sweep.to_csv(os.path.join(out_dir, "threshold_sweep.csv"), index=False)
    plot_sweep(sweep, os.path.join(out_dir, "threshold_sweep.png"))

    keep_cols = [c for c in ("path", "source", "domain", "class") if c in meta.columns]
    preds_df = meta[keep_cols].copy()
    preds_df["pred"] = [CLASS_NAMES[i] for i in pred]
    preds_df["confidence"] = conf
    for i, name in enumerate(CLASS_NAMES):
        preds_df[f"prob_{name}"] = probs[:, i]
    preds_df.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{args.split}: accuracy={acc:.4f}  macro-F1={macro_f1:.4f}  "
          f"melanoma recall={metrics['melanoma_recall']:.3f}  ECE={metrics['ece']:.3f}")
    print("\nPer class:")
    print(table.round(4).to_string(index=False))
    print("\nThreshold sweep (reject predictions below the threshold):")
    print(sweep.round(4).to_string(index=False))
    print(f"\nFiles written to {out_dir}/")

    if args.log_mlflow:
        import mlflow

        from src.tracking import init_tracking
        init_tracking()
        run_name = f"eval-{args.split}-{os.path.splitext(os.path.basename(args.checkpoint))[0]}"
        mlflow.start_run(run_name=run_name)
        try:
            mlflow.log_params({"checkpoint": os.path.basename(args.checkpoint),
                               "split": args.split, "tencrop": args.tencrop,
                               "backbone": backbone})
            mlflow.log_metrics({f"{args.split}_{k}": v for k, v in metrics.items()
                                if isinstance(v, float)})
            mlflow.log_metrics({f"{args.split}_recall_{r['class']}": float(r["recall"])
                                for _, r in table.iterrows()})
            mlflow.log_artifacts(out_dir)
        finally:
            mlflow.end_run()


if __name__ == "__main__":
    main()