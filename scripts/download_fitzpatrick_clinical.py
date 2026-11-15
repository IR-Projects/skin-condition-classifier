"""
Download the clinical (ordinary-photo) images of melanoma, basal cell carcinoma,
common moles (nevus) and seborrheic keratosis from Fitzpatrick17k.

Why: our melanoma / nevus / bcc / seborrheic_keratosis classes come only from
ISIC and HAM10000, which are dermoscopy images. Adding clinical photos of the same
conditions stops the model from using "does this look like dermoscopy?" as a shortcut.

Fitzpatrick17k does not ship image files, only a CSV with the URL of each image on
two public atlas websites. Some links are dead; those are logged and skipped.
Licence: CC BY-NC-SA 3.0 (non-commercial, share-alike). Images belong to the
atlases (Atlas Dermatologico, DermaAmin). Keep the attribution in the README.

Run from the repo root:
    python scripts/download_fitzpatrick_clinical.py --limit 20        # smoke test
    python scripts/download_fitzpatrick_clinical.py                   # everything

Output (default --out data/raw/fitzpatrick17k_clinical):
    <out>/<class>/<md5hash>.jpg
    <out>/metadata.csv     one row per downloaded image: class, label, skin tone, url, path
    <out>/failed.csv       URLs that could not be downloaded, with the reason
Re-running resumes: files already on disk are skipped.
"""
import argparse
import csv
import io
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from PIL import Image

# Fitzpatrick17k label  ->  our class. Conservative on purpose.
LABEL_MAP = {
    "melanoma": "melanoma",
    "superficial spreading melanoma ssm": "melanoma",
    "malignant melanoma": "melanoma",
    "basal cell carcinoma": "bcc",
    "solid cystic basal cell carcinoma": "bcc",
    "basal cell carcinoma morpheiform": "bcc",
    "nevocytic nevus": "nevus",
    "seborrheic keratosis": "seborrheic_keratosis",
}
# Other benign melanocytic moles. Off by default (our nevus class = common moles).
EXTRA_NEVUS = {"halo nevus": "nevus", "congenital nevus": "nevus"}

MIN_SIDE = 100  # smaller than this is a thumbnail or an error image
USER_AGENT = "Mozilla/5.0 (research; skin-condition-classifier student project)"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="fitzpatrick17k.csv")
    p.add_argument("--out", default="data/raw/fitzpatrick17k_clinical")
    p.add_argument("--include-extra-nevus", action="store_true",
                   help="also take 'halo nevus' and 'congenital nevus' as nevus")
    p.add_argument("--workers", type=int, default=4,
                   help="parallel downloads (keep it small, these are small public sites)")
    p.add_argument("--delay", type=float, default=0.5,
                   help="seconds each worker waits between requests")
    p.add_argument("--timeout", type=float, default=20.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    return p.parse_args()


def select_rows(df, extra):
    label_map = dict(LABEL_MAP)
    if extra:
        label_map.update(EXTRA_NEVUS)
    sel = df[df["label"].isin(label_map)].copy()
    sel["class"] = sel["label"].map(label_map)
    # rows a reviewer flagged as wrongly labelled
    wrong = sel["qc"].fillna("").astype(str).str.startswith("3")
    print(f"Excluding {int(wrong.sum())} row(s) flagged 'Wrongly labelled' in the qc column")
    sel = sel[~wrong]
    return sel[sel["url"].notna()].drop_duplicates("md5hash")


def fetch(url, timeout, retries):
    last = "unknown error"
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ctype = r.headers.get("Content-Type", "")
                data = r.read()
            if not ctype.lower().startswith("image/"):
                return None, f"not an image (Content-Type: {ctype or 'none'})"
            return data, None
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code in (404, 403, 410):  # retrying will not help
                return None, last
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5 * (attempt + 1))
    return None, last


def download_one(row, out_dir, args):
    """Returns (row, path_or_None, error_or_None)."""
    cls_dir = os.path.join(out_dir, row["class"])
    path = os.path.join(cls_dir, f"{row['md5hash']}.jpg")
    if os.path.exists(path):
        return row, path, None
    time.sleep(args.delay)
    data, err = fetch(row["url"], args.timeout, args.retries)
    if err:
        return row, None, err
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()  # fully decode: catches truncated files
            if min(img.size) < MIN_SIDE:
                return row, None, f"too small ({img.size[0]}x{img.size[1]})"
            os.makedirs(cls_dir, exist_ok=True)
            img.convert("RGB").save(path, format="JPEG", quality=95)
    except Exception as exc:
        return row, None, f"unreadable image: {type(exc).__name__}"
    return row, path, None


def main():
    args = parse_args()
    if not os.path.exists(args.csv):
        sys.exit(f"{args.csv} not found. Run from the repo root or pass --csv.")
    df = pd.read_csv(args.csv)
    sel = select_rows(df, args.include_extra_nevus)
    if args.limit:
        sel = sel.head(args.limit)
    print(f"Rows to fetch: {len(sel)}")
    print(sel["class"].value_counts().to_string(), "\n")

    os.makedirs(args.out, exist_ok=True)
    ok_rows, failed = [], []
    rows = sel.to_dict("records")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, r, args.out, args) for r in rows]
        for n, fut in enumerate(as_completed(futures), 1):
            row, path, err = fut.result()
            if err:
                failed.append({"md5hash": row["md5hash"], "class": row["class"],
                               "url": row["url"], "reason": err})
            else:
                ok_rows.append({
                    "md5hash": row["md5hash"], "class": row["class"], "label": row["label"],
                    "fitzpatrick_scale": row.get("fitzpatrick_scale"),
                    "url": row["url"], "path": path.replace("\\", "/"),
                })
            if n % 50 == 0 or n == len(rows):
                print(f"{n}/{len(rows)} done  ok={len(ok_rows)} failed={len(failed)} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    meta = pd.DataFrame(ok_rows).sort_values("md5hash") if ok_rows else pd.DataFrame(
        columns=["md5hash", "class", "label", "fitzpatrick_scale", "url", "path"])
    meta.to_csv(os.path.join(args.out, "metadata.csv"), index=False)
    with open(os.path.join(args.out, "failed.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["md5hash", "class", "url", "reason"])
        w.writeheader()
        w.writerows(failed)

    print("\nDownloaded per class (requested -> got):")
    req = sel["class"].value_counts()
    got = meta["class"].value_counts() if len(meta) else pd.Series(dtype=int)
    for c in req.index:
        print(f"  {c:22s} {req[c]:4d} -> {int(got.get(c, 0)):4d}")
    if failed:
        why = pd.Series([x["reason"].split(" (")[0] for x in failed]).value_counts()
        print("\nWhy downloads failed:")
        print(why.to_string())
    print(f"\nWrote {os.path.join(args.out, 'metadata.csv')} and failed.csv")


if __name__ == "__main__":
    main()