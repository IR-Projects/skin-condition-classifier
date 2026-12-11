"""
Seed-ensemble + "uncertain" threshold, computed from the predictions.csv files that
entrypoint/evaluate.py already writes (they contain every class probability).
No GPU and no model files needed for this step.

Two modes, to keep validation and test apart:

  1) VAL  -> choose.  Compares one model against the average of several seeds,
             keeps the better one (by macro-F1), and picks the confidence threshold
             below which the app answers "uncertain" instead of a diagnosis.
             Writes chosen.json.

     python scripts/ensemble_threshold.py val \
         --preds reports/val_seed42/predictions.csv reports/val_seed1/predictions.csv \
                 reports/val_seed2/predictions.csv \
         --target-precision 0.95 --out-dir reports/ensemble_val

  2) TEST -> apply.  Reads chosen.json, changes nothing, reports once.

     python scripts/ensemble_threshold.py test \
         --preds reports/test_seed42/predictions.csv reports/test_seed1/predictions.csv \
                 reports/test_seed2/predictions.csv \
         --config reports/ensemble_val/chosen.json --out-dir reports/ensemble_test

The files must be listed in the same order in both modes (the first one is the
"single model" used for the single-vs-ensemble comparison).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402

GRID = np.round(np.arange(0.30, 0.995, 0.01), 2)


# ----------------------------------------------------------------- loading
def load(paths):
    dfs = [pd.read_csv(p) for p in paths]
    base = dfs[0]
    for p, d in zip(paths[1:], dfs[1:]):
        if len(d) != len(base) or not (d["path"].values == base["path"].values).all():
            raise SystemExit(f"{p}: rows differ from {paths[0]} (different split or order?)")
    cols = [c for c in base.columns if c.startswith("prob_")]
    classes = [c[5:] for c in cols]
    probs = np.stack([d[cols].to_numpy(float) for d in dfs])  # (models, N, classes)
    y = base["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise SystemExit("some 'class' values are not among the prob_* columns")
    return base, classes, probs, y.astype(int)


# ----------------------------------------------------------------- metrics
def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def summary(probs, y, classes):
    pred, conf = probs.argmax(1), probs.max(1)
    mel = classes.index("melanoma")
    p, r, _, _ = precision_recall_fscore_support(
        y, pred, labels=list(range(len(classes))), zero_division=0)
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "melanoma_recall": float(r[mel]), "melanoma_precision": float(p[mel]),
            "ece": ece(conf, (pred == y).astype(float))}


def sweep(probs, y, classes, grid=GRID):
    pred, conf = probs.argmax(1), probs.max(1)
    mel = classes.index("melanoma")
    is_mel = y == mel
    labels = list(range(len(classes)))
    rows = []
    for t in grid:
        acc = conf >= t
        n = int(acc.sum())
        macro_p = (precision_recall_fscore_support(
            y[acc], pred[acc], labels=labels, average="macro", zero_division=0)[0]
            if n else float("nan"))
        pm = (pred == mel) & acc
        rows.append({
            "threshold": float(t), "coverage": n / len(y),
            "accuracy_on_accepted": float((pred[acc] == y[acc]).mean()) if n else float("nan"),
            "macro_precision_on_accepted": float(macro_p),
            "wrong_answers": int(((pred != y) & acc).sum()),
            "melanoma_precision": float((pm & is_mel).sum() / pm.sum()) if pm.sum() else float("nan"),
            # an "uncertain" melanoma is NOT missed: the user is told to see a doctor
            "melanoma_recall_strict": float((pm & is_mel).sum() / is_mel.sum()),
            "melanoma_recall_or_referred": float((pm | ~acc)[is_mel].mean()),
        })
    return pd.DataFrame(rows)


def class_report(probs, y, classes, thr):
    pred, conf = probs.argmax(1), probs.max(1)
    acc = conf >= thr
    rows = []
    for i, c in enumerate(classes):
        n = int((y == i).sum())
        tp0, fp0 = int(((pred == i) & (y == i)).sum()), int(((pred == i) & (y != i)).sum())
        tp1, fp1 = int(((pred == i) & (y == i) & acc).sum()), int(((pred == i) & (y != i) & acc).sum())
        rows.append({"class": c, "support": n,
                     "false_positives_before": fp0, "false_positives_after": fp1,
                     "precision_before": tp0 / max(tp0 + fp0, 1),
                     "precision_after": tp1 / max(tp1 + fp1, 1),
                     "recall_before": tp0 / max(n, 1), "recall_after_strict": tp1 / max(n, 1),
                     "referred_uncertain": float(((~acc) & (y == i)).sum() / max(n, 1))})
    return pd.DataFrame(rows)


def confusion_with_uncertain(probs, y, classes, thr, path_png, path_csv):
    pred = np.where(probs.max(1) >= thr, probs.argmax(1), len(classes))
    cm = confusion_matrix(y, pred, labels=list(range(len(classes) + 1)))[: len(classes)]
    cols = list(classes) + ["uncertain"]
    pd.DataFrame(cm, index=classes, columns=cols).to_csv(path_csv)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for ax, data, title, fmt in ((axes[0], cm, "Counts", "d"),
                                 (axes[1], norm, "Row-normalised", ".2f")):
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > data.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path_png, dpi=120)
    plt.close(fig)


def plot_sweep(sw, thr, path):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(sw["threshold"], sw["coverage"], label="coverage (answered)")
    ax.plot(sw["threshold"], sw["accuracy_on_accepted"], label="accuracy on answered")
    ax.plot(sw["threshold"], sw["macro_precision_on_accepted"], label="macro precision on answered")
    ax.plot(sw["threshold"], sw["melanoma_recall_strict"], label="melanoma recall (uncertain = missed)")
    ax.plot(sw["threshold"], sw["melanoma_recall_or_referred"], label="melanoma caught or referred")
    ax.axvline(thr, color="k", ls="--", lw=1, label=f"chosen = {thr:.2f}")
    ax.set_xlabel("confidence threshold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------- modes
def pick_probs(probs, mode):
    return probs.mean(0) if mode == "ensemble" else probs[0]


def run_val(args):
    base, classes, probs, y = load(args.preds)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(args.preds)} model(s), {len(y)} validation images\n")
    rows = {f"model {i + 1} ({os.path.basename(os.path.dirname(p)) or p})": summary(probs[i], y, classes)
            for i, p in enumerate(args.preds)}
    rows["ENSEMBLE (mean of all)"] = summary(probs.mean(0), y, classes)
    table = pd.DataFrame(rows).T
    print(table.round(4).to_string())
    table.to_csv(os.path.join(args.out_dir, "val_models.csv"))

    single, ens = table.iloc[0]["macro_f1"], table.loc["ENSEMBLE (mean of all)", "macro_f1"]
    mode = "ensemble" if (len(args.preds) > 1 and ens > single) else "single"
    print(f"\nmacro-F1: first model {single:.4f} vs ensemble {ens:.4f}  ->  keep: {mode.upper()}")

    chosen = pick_probs(probs, mode)
    sw = sweep(chosen, y, classes)
    sw.to_csv(os.path.join(args.out_dir, "val_threshold_sweep.csv"), index=False)
    ok = sw[sw["macro_precision_on_accepted"] >= args.target_precision]
    if ok.empty:
        thr = float(sw["threshold"].max())
        print(f"\nWARNING: no threshold reaches macro precision {args.target_precision}; using {thr}")
    else:
        thr = float(ok["threshold"].min())  # lowest threshold that meets the target = most images answered
    row = sw[np.isclose(sw["threshold"], thr)].iloc[0]
    print(f"\nTarget: macro precision on answered images >= {args.target_precision}")
    print(f"Chosen threshold = {thr:.2f}")
    print(f"  answers {row['coverage']:.1%} of images, says 'uncertain' for {1 - row['coverage']:.1%}")
    print(f"  accuracy on answered: {row['accuracy_on_accepted']:.4f}   "
          f"wrong answers: {int(row['wrong_answers'])} (without threshold: "
          f"{int((chosen.argmax(1) != y).sum())})")
    print(f"  melanoma recall if uncertain counts as missed: {row['melanoma_recall_strict']:.3f}")
    print(f"  melanoma caught OR referred to a doctor:       {row['melanoma_recall_or_referred']:.3f}")
    print("\nPer class on validation, before vs after the threshold:")
    rep = class_report(chosen, y, classes, thr)
    print(rep.round(3).to_string(index=False))
    rep.to_csv(os.path.join(args.out_dir, "val_class_report.csv"), index=False)
    plot_sweep(sw, thr, os.path.join(args.out_dir, "val_threshold_sweep.png"))
    with open(os.path.join(args.out_dir, "chosen.json"), "w") as f:
        json.dump({"mode": mode, "threshold": thr, "target_macro_precision": args.target_precision,
                   "n_models": len(args.preds)}, f, indent=2)
    print(f"\nSaved {os.path.join(args.out_dir, 'chosen.json')} - use it for the test run. "
          f"Do not change it after seeing test numbers.")


def run_test(args):
    cfg = json.load(open(args.config))
    base, classes, probs, y = load(args.preds)
    if len(args.preds) != cfg["n_models"]:
        raise SystemExit(f"config was made with {cfg['n_models']} model(s), got {len(args.preds)}")
    os.makedirs(args.out_dir, exist_ok=True)
    chosen, thr = pick_probs(probs, cfg["mode"]), cfg["threshold"]
    print(f"TEST ({len(y)} images) | mode: {cfg['mode']} | threshold fixed on val: {thr:.2f}\n")
    s = summary(chosen, y, classes)
    print("Without threshold:   " + "  ".join(f"{k}={v:.4f}" for k, v in s.items()))
    sw = sweep(chosen, y, classes, grid=[thr])
    r = sw.iloc[0]
    print(f"With threshold {thr:.2f}:  answers {r['coverage']:.1%} of images | "
          f"accuracy on answered {r['accuracy_on_accepted']:.4f} | "
          f"macro precision {r['macro_precision_on_accepted']:.4f}")
    print(f"  wrong answers {int(r['wrong_answers'])} (was {int((chosen.argmax(1) != y).sum())})")
    print(f"  melanoma recall (uncertain = missed): {r['melanoma_recall_strict']:.3f} | "
          f"caught or referred: {r['melanoma_recall_or_referred']:.3f} | "
          f"melanoma precision: {r['melanoma_precision']:.3f}")
    rep = class_report(chosen, y, classes, thr)
    print("\nPer class, before vs after:")
    print(rep.round(3).to_string(index=False))
    rep.to_csv(os.path.join(args.out_dir, "test_class_report.csv"), index=False)
    confusion_with_uncertain(chosen, y, classes, thr,
                             os.path.join(args.out_dir, "test_confusion_with_uncertain.png"),
                             os.path.join(args.out_dir, "test_confusion_with_uncertain.csv"))
    if "domain" in base.columns:
        acc_m = chosen.max(1) >= thr
        ok = chosen.argmax(1) == y
        dom = pd.DataFrame({"domain": base["domain"], "answered": acc_m, "ok": ok & acc_m})
        g = dom.groupby("domain").agg(n=("ok", "size"), answered=("answered", "mean"))
        g["accuracy_on_answered"] = dom[dom["answered"]].groupby("domain")["ok"].mean()
        print("\nPer domain:")
        print(g.round(4).to_string())
        g.to_csv(os.path.join(args.out_dir, "test_per_domain.csv"))
    pd.DataFrame([{**s, **{f"thr_{k}": v for k, v in r.items()}}]).to_csv(
        os.path.join(args.out_dir, "test_summary.csv"), index=False)
    print(f"\nFiles written to {args.out_dir}/")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["val", "test"])
    p.add_argument("--preds", nargs="+", required=True, help="predictions.csv files, same order always")
    p.add_argument("--target-precision", type=float, default=0.95,
                   help="val only: macro precision wanted on the images that get an answer")
    p.add_argument("--config", help="test only: chosen.json from the val run")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    if args.mode == "test" and not args.config:
        raise SystemExit("test mode needs --config (the chosen.json from the val run)")
    run_val(args) if args.mode == "val" else run_test(args)


if __name__ == "__main__":
    main()
