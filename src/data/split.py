"""
Patient-level stratified train/val/test split.

Reads data/manifest_deduped.csv, writes:
    data/splits/train.csv
    data/splits/val.csv
    data/splits/test.csv

Split is 60/10/30 (train/val/test). Whole groups (group_id = patient_id where
available, lesion_id as fallback, image path for datasets with no patient info)
go to one split, so a patient never appears in two splits. Every class AND
every imaging domain (dermoscopy / clinical photo) is stratified, so each
class keeps the same mix of photo styles in every split.
"""
import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
MANIFEST = os.path.join(DATA_DIR, "manifest_deduped.csv")
OUT_DIR = os.path.join(DATA_DIR, "splits")

RATIOS = {"train": 0.60, "val": 0.10, "test": 0.30}
SEED = 42
DERMOSCOPY_SOURCES = ("isic", "ham")  # a source containing one of these is dermoscopy


def add_domain(df):
    """dermoscopy for ISIC / HAM10000, clinical photo for everything else."""
    src = df["source"].astype(str).str.lower()
    df["domain"] = np.where(src.map(lambda s: any(k in s for k in DERMOSCOPY_SOURCES)),
                            "dermoscopy", "clinical")
    return df


def grouped_stratified_split(df, strata, group_col, ratios, seed):
    """Assign whole groups to splits, keeping each stratum close to the target ratios.

    Greedy: every group goes to the split that is furthest below its target for
    the strata the group contains. Rarest strata are placed first.
    """
    rng = np.random.default_rng(seed)
    tmp = pd.DataFrame({"g": df[group_col].astype(str).values, "s": strata.astype(str).values})
    total = tmp["s"].value_counts()
    target = {sp: {s: ratios[sp] * total[s] for s in total.index} for sp in ratios}
    have = {sp: {s: 0 for s in total.index} for sp in ratios}
    gstats = {g: d["s"].value_counts().to_dict() for g, d in tmp.groupby("g")}
    order = sorted(gstats, key=lambda g: (min(total[s] for s in gstats[g]), rng.random()))

    assign = {}
    for g in order:
        best, best_score = None, -1e18
        for sp in ratios:
            score = sum((target[sp][s] - have[sp][s]) / max(target[sp][s], 1.0) * n
                        for s, n in gstats[g].items())
            if score > best_score:
                best, best_score = sp, score
        assign[g] = best
        for s, n in gstats[g].items():
            have[best][s] += n
    out = df.copy()
    out["split"] = tmp["g"].map(assign).values
    return out


def main():
    print(f"Loading manifest: {MANIFEST}")
    df = pd.read_csv(MANIFEST)
    print(f"Total rows: {len(df)}")

    # ISIC and HAM10000 share image IDs: put the same image in the same group.
    df["_stem"] = (df["path"].str.replace("\\", "/", regex=False)
                   .str.split("/").str[-1].str.rsplit(".", n=1).str[0])
    ham = df[df["source"] == "HAM10000"]
    ham_map = dict(zip(ham["_stem"], ham["group_id"]))
    isic = df["source"] == "ISIC"
    df.loc[isic, "group_id"] = df.loc[isic, "_stem"].map(ham_map).fillna(df.loc[isic, "group_id"])
    df = df.drop(columns="_stem")

    df = add_domain(df)
    df = grouped_stratified_split(df, df["class"] + "|" + df["domain"], "group_id", RATIOS, SEED)

    # ---- Sanity checks ----
    print("\nClass x domain distribution per split:")
    print(pd.crosstab([df["class"], df["domain"]], df["split"])[list(RATIOS)])

    print("\nSplit sizes:")
    print(df["split"].value_counts())

    leaks = df.groupby("group_id")["split"].nunique()
    n_leaks = int((leaks > 1).sum())
    print(f"\nGroups appearing in more than one split: {n_leaks}")
    if n_leaks > 0:
        print("WARNING: leakage detected — inspect those group_ids.")

    # ---- Save ----
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in RATIOS:
        sub = df[df["split"] == name].drop(columns=["split"])
        out = os.path.join(OUT_DIR, f"{name}.csv")
        sub.to_csv(out, index=False)
        print(f"Wrote {out}  ({len(sub)} rows)")


if __name__ == "__main__":
    main()