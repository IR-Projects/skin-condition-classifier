"""Turn PAD-UFES-20 into a clean clinical-photo manifest.

Reads  <root>/metadata.csv  and finds every image under <root> (any sub-folder,
e.g. images/imgs_part_1 ...).  Keeps only the four classes this project has:
  MEL -> melanoma, BCC -> bcc, NEV -> nevus, SEK -> seborrheic_keratosis
(ACK and SCC have no class here and are dropped).

Writes <root>/pad_clean.csv with columns:
  path, label, source, domain, group_id, diagnostic, biopsed
`path` is relative to --repo-root with forward slashes.
group_id is the patient id, so one patient never lands in two splits.

Usage (from the repo root):
  python scripts/prepare_pad_ufes.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "MEL": "melanoma",
    "BCC": "bcc",
    "NEV": "nevus",
    "SEK": "seborrheic_keratosis",
}
IMG_EXT = {".png", ".jpg", ".jpeg"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/pad_ufes_20")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--metadata", default=None, help="default: <root>/metadata.csv")
    args = ap.parse_args()

    root = Path(args.root)
    repo = Path(args.repo_root).resolve()
    meta_path = Path(args.metadata) if args.metadata else root / "metadata.csv"
    if not meta_path.exists():
        print(f"ERROR: {meta_path} not found")
        return 1

    meta = pd.read_csv(meta_path)
    meta.columns = [c.strip() for c in meta.columns]
    print(f"metadata rows: {len(meta)}  columns: {len(meta.columns)}")

    for col in ("patient_id", "diagnostic"):
        if col not in meta.columns:
            print(f"ERROR: column '{col}' missing. Columns are: {list(meta.columns)}")
            return 1
    img_col = "img_id" if "img_id" in meta.columns else None
    if img_col is None:
        print(f"ERROR: no 'img_id' column. Columns are: {list(meta.columns)}")
        return 1

    # index every image file by its file name
    index: dict[str, list[Path]] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            index.setdefault(p.name, []).append(p)
    n_files = sum(len(v) for v in index.values())
    dup_names = [k for k, v in index.items() if len(v) > 1]
    print(f"image files found under {root}: {n_files}")
    if dup_names:
        print(f"WARNING: {len(dup_names)} file names appear in more than one folder "
              f"(first: {dup_names[0]}); using the first one found")

    meta["diagnostic"] = meta["diagnostic"].astype(str).str.strip().str.upper()
    print("\ndiagnostic counts in metadata (all rows):")
    print(meta["diagnostic"].value_counts().to_string())

    keep = meta[meta["diagnostic"].isin(LABEL_MAP)].copy()
    rows, missing = [], []
    for _, r in keep.iterrows():
        name = str(r[img_col]).strip()
        hits = index.get(name)
        if not hits:
            missing.append(name)
            continue
        rel = os.path.relpath(hits[0].resolve(), repo).replace("\\", "/")
        rows.append({
            "path": rel,
            "label": LABEL_MAP[r["diagnostic"]],
            "source": "pad_ufes_20",
            "domain": "clinical",
            "group_id": f"pad_{str(r['patient_id']).strip()}",
            "diagnostic": r["diagnostic"],
            "biopsed": r.get("biopsed", ""),
        })

    out = pd.DataFrame(rows)
    out_path = root / "pad_clean.csv"
    out.to_csv(out_path, index=False)

    print(f"\nkept {len(out)} images, {out['group_id'].nunique()} patients "
          f"(dropped ACK/SCC: {len(meta) - len(keep)}; image file missing: {len(missing)})")
    if missing:
        print("first missing names:", missing[:5])
    print("\nper class (images / patients):")
    g = out.groupby("label")
    print(pd.DataFrame({"images": g.size(), "patients": g["group_id"].nunique()}).to_string())
    if "biopsed" in out.columns:
        print("\nbiopsy-confirmed share per class:")
        b = out.assign(b=out["biopsed"].astype(str).str.upper().eq("TRUE"))
        print(b.groupby("label")["b"].mean().round(2).to_string())
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())