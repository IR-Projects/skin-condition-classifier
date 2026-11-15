"""Add clinical-photo data (PAD-UFES-20 + Fitzpatrick17k) to the existing splits.

By default ALL images (old + new) are re-split 60/10/30 (train/val/test), grouped so
one patient never lands in two splits, and stratified by class AND domain
(dermoscopy / clinical) so every class has clinical photos in every split.
Use --keep-old-splits to freeze the old splits and split only the new images.

Reads   data/splits/{train,val,test}.csv
        data/raw/pad_ufes_20/pad_clean.csv                 (prepare_pad_ufes.py)
        data/raw/fitzpatrick17k_clinical/metadata.csv      (download_fitzpatrick_clinical.py)
Writes  data/splits_v2/{train,val,test}.csv   (old columns + domain)
        data/manifest_v2.csv                  (path,class,split,... for pack_dataset.py)
        data/splits_v2/clinical_report.txt

Run from the repo root:  python scripts/add_clinical.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SPLITS = ("train", "val", "test")
OLD_COLS = ["path", "class", "source", "patient_id", "lesion_id", "group_id", "phash"]


# ---------------------------------------------------------------- perceptual hash
def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] = np.sqrt(1.0 / n)
    return m


_D = _dct_matrix(32)


def phash64(path: str) -> int | None:
    """64-bit DCT perceptual hash (same idea as imagehash.phash)."""
    try:
        with Image.open(path) as im:
            g = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        a = np.asarray(g, dtype=np.float64)
        low = (_D @ a @ _D.T)[:8, :8]
        bits = (low > np.median(low)).flatten()
        return int("".join("1" if b else "0" for b in bits), 2)
    except Exception:
        return None


# ------------------------------------------------------------------- loaders
def load_new(repo: Path, pad_csv: Path, fitz_csv: Path) -> pd.DataFrame:
    parts = []
    if pad_csv.exists():
        p = pd.read_csv(pad_csv)
        parts.append(pd.DataFrame({
            "path": p["path"], "class": p["label"], "source": "PAD-UFES-20",
            "patient_id": p["group_id"].str.replace("pad_", "", n=1, regex=False),
            "lesion_id": "", "group_id": p["group_id"]}))
    else:
        print(f"WARNING: {pad_csv} not found")
    if fitz_csv.exists():
        f = pd.read_csv(fitz_csv)
        parts.append(pd.DataFrame({
            "path": f["path"], "class": f["class"], "source": "Fitzpatrick17k",
            "patient_id": "", "lesion_id": "",
            "group_id": "fitz_" + f["md5hash"].astype(str)}))
    else:
        print(f"WARNING: {fitz_csv} not found")
    if not parts:
        sys.exit("No new data found.")
    df = pd.concat(parts, ignore_index=True)
    df["path"] = df["path"].astype(str).str.replace("\\", "/", regex=False)
    exists = df["path"].map(lambda p: (repo / p).exists())
    if (~exists).any():
        print(f"WARNING: {int((~exists).sum())} new rows point to missing files; dropped")
    return df[exists].reset_index(drop=True)


def dedupe(df: pd.DataFrame, repo: Path, max_dist: int = 2) -> pd.DataFrame:
    """Drop near-duplicate images. If duplicates disagree on the label, drop all of them."""
    hashes = [phash64(str(repo / p)) for p in df["path"]]
    df = df.assign(phash=[("" if h is None else f"{h:016x}") for h in hashes])
    ok = [i for i, h in enumerate(hashes) if h is not None]
    parent = list(range(len(df)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    hv = np.array([hashes[i] for i in ok], dtype=np.uint64)
    for a in range(len(ok)):
        x = hv[a] ^ hv[a + 1:]
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for off in np.nonzero(d <= max_dist)[0]:
            parent[find(ok[a])] = find(ok[a + 1 + int(off)])
    root = pd.Series([find(i) for i in range(len(df))])
    keep, dropped_conflict, dropped_dup = [], 0, 0
    for idx in root.groupby(root).groups.values():
        idx = list(idx)
        if len(idx) == 1:
            keep.append(idx[0])
            continue
        if df.loc[idx, "class"].nunique() > 1:
            dropped_conflict += len(idx)
            continue
        keep.append(idx[0])
        dropped_dup += len(idx) - 1
    bad = [i for i in range(len(df)) if hashes[i] is None]
    keep = [i for i in keep if hashes[i] is not None]
    print(f"dedupe: removed {dropped_dup} duplicates, {dropped_conflict} label-conflict images, "
          f"{len(bad)} unreadable")
    return df.loc[sorted(keep)].reset_index(drop=True)


# ------------------------------------------------------------------ splitting
def split_groups(df: pd.DataFrame, fracs: dict[str, float], seed: int,
                 strata: pd.Series | None = None) -> pd.Series:
    """Assign whole groups to splits, tracking per-stratum targets (greedy deficit).

    A stratum is a class (or class|domain). A group is never broken up.
    """
    rng = np.random.default_rng(seed)
    st = (df["class"] if strata is None else strata).astype(str)
    tmp = pd.DataFrame({"g": df["group_id"].astype(str).values, "s": st.values})
    total = tmp["s"].value_counts()
    target = {sp: {c: fracs[sp] * total[c] for c in total.index} for sp in fracs}
    have = {sp: {c: 0 for c in total.index} for sp in fracs}
    gstats = {g: d["s"].value_counts().to_dict() for g, d in tmp.groupby("g")}
    # rarest strata first, so scarce ones are balanced best
    order = sorted(gstats, key=lambda g: (min(total[c] for c in gstats[g]), rng.random()))
    assign: dict[str, str] = {}
    for g in order:
        best, best_score = None, -1e18
        for sp in fracs:
            score = sum((target[sp][c] - have[sp][c]) / max(target[sp][c], 1.0) * n
                        for c, n in gstats[g].items())
            if score > best_score:
                best, best_score = sp, score
        assign[g] = best
        for c, n in gstats[g].items():
            have[best][c] += n
    return pd.Series(tmp["g"].map(assign).values, index=df.index)


# ----------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--out-dir", default="data/splits_v2")
    ap.add_argument("--pad", default="data/raw/pad_ufes_20/pad_clean.csv")
    ap.add_argument("--fitz", default="data/raw/fitzpatrick17k_clinical/metadata.csv")
    ap.add_argument("--dermoscopy-sources", default="isic,ham",
                    help="comma list; a source containing any of these (case-insensitive) is dermoscopy")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.30)
    ap.add_argument("--keep-old-splits", action="store_true",
                    help="freeze the old split membership and split only the new images")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    repo = Path(args.repo_root).resolve()

    old = {s: pd.read_csv(repo / args.splits_dir / f"{s}.csv") for s in SPLITS}
    for s in SPLITS:
        old[s]["split"] = s
    old_df = pd.concat(old.values(), ignore_index=True)
    old_df["path"] = old_df["path"].astype(str).str.replace("\\", "/", regex=False)
    derm = [x.strip().lower() for x in args.dermoscopy_sources.split(",") if x.strip()]
    old_df["domain"] = old_df["source"].astype(str).str.lower().map(
        lambda s: "dermoscopy" if any(k in s for k in derm) else "clinical")
    print("EXISTING data: source x domain  (check this is right!)")
    print(pd.crosstab(old_df["source"], old_df["domain"]).to_string(), "\n")

    new = load_new(repo, repo / args.pad, repo / args.fitz)
    print(f"new images before dedupe: {len(new)}")
    new = dedupe(new, repo)
    new["domain"] = "clinical"

    clash = set(new["group_id"]) & set(old_df["group_id"].astype(str))
    if clash:
        sys.exit(f"ERROR: {len(clash)} new group ids already exist in the old splits")
    fracs = {"train": 1 - args.val_frac - args.test_frac,
             "val": args.val_frac, "test": args.test_frac}
    print(f"split ratios train/val/test = {fracs['train']:.2f}/{fracs['val']:.2f}/{fracs['test']:.2f}")
    if args.keep_old_splits:
        new["split"] = split_groups(new, fracs, args.seed, new["class"] + "|" + new["domain"])
        allv = pd.concat([old_df, new], ignore_index=True)
    else:
        allv = pd.concat([old_df.drop(columns="split"), new.drop(columns="split", errors="ignore")],
                         ignore_index=True)
        allv["split"] = split_groups(allv, fracs, args.seed, allv["class"] + "|" + allv["domain"])
        new = allv.iloc[len(old_df):]
    allv["phash"] = allv["phash"].fillna("")

    # ---- safety checks
    assert allv["path"].is_unique, "duplicate paths"
    gs = allv.groupby("group_id")["split"].nunique()
    assert (gs == 1).all(), f"{int((gs > 1).sum())} groups appear in more than one split"
    print("checks passed: unique paths, no group in more than one split")

    out = repo / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cols = OLD_COLS + ["domain"]
    for s in SPLITS:
        allv[allv["split"] == s][cols].to_csv(out / f"{s}.csv", index=False)
    allv[cols + ["split"]].to_csv(repo / "data" / "manifest_v2.csv", index=False)

    lines = ["Images per class x domain x split", ""]
    t = allv.groupby(["class", "domain", "split"]).size().unstack(fill_value=0)
    t = t.reindex(columns=list(SPLITS), fill_value=0)
    lines.append(t.to_string())
    lines += ["", "Totals per split: " + str(allv["split"].value_counts().to_dict()),
              "", "New clinical images by source and split:",
              pd.crosstab(new["source"], new["split"]).to_string()]
    text = "\n".join(lines)
    (out / "clinical_report.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nwrote {out}/ and data/manifest_v2.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())