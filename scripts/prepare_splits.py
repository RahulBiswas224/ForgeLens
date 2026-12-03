"""Turn a folder of images into train / val / test CSV files.

Expected layout:
    <root>/real/   authentic images
    <root>/fake/   forged images

Splitting is done by GROUP, not by file. All files that share a group (for
example edits made from the same source photo) land in the same split. That
stops the model from seeing a near-copy of a test image during training,
which would make the results look better than they really are.

By default the group is the file name without its extension (so each file is
its own group). If your dataset names carry a source id, pass a regular
expression whose first group captures it, for example:
    --group-regex "(\\d{5})"

Ground-truth masks are optional. Give --mask-dir and each fake image will be
matched to a mask with the same file name (plus --mask-suffix if needed).
"""
import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from forgelens import config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(config.ROOT)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder that contains real/ and fake/")
    ap.add_argument("--out", required=True, help="folder for train.csv, val.csv, test.csv")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--group-regex", default=None)
    ap.add_argument("--mask-dir", default=None)
    ap.add_argument("--mask-suffix", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    pattern = re.compile(args.group_regex) if args.group_regex else None
    mask_dir = Path(args.mask_dir) if args.mask_dir else None

    items = []
    for label, sub in ((0, "real"), (1, "fake")):
        folder = root / sub
        if not folder.is_dir():
            sys.exit(f"Folder not found: {folder}")
        for f in sorted(folder.rglob("*")):
            if f.suffix.lower() not in IMAGE_EXTS:
                continue
            group = f.stem
            if pattern:
                m = pattern.search(f.stem)
                if m:
                    group = m.group(1)
            mask = ""
            if mask_dir and label == 1:
                for ext in IMAGE_EXTS:
                    cand = mask_dir / f"{f.stem}{args.mask_suffix}{ext}"
                    if cand.exists():
                        mask = rel(cand)
                        break
            items.append({"path": rel(f), "label": label, "mask_path": mask, "group": group})

    if not items:
        sys.exit("No images found.")

    groups = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    order = list(groups)
    random.Random(args.seed).shuffle(order)

    targets = {"train": 1 - args.val - args.test, "val": args.val, "test": args.test}
    counts = {k: 0 for k in targets}
    assigned = {k: [] for k in targets}
    total = len(items)
    for g in order:
        # Give the group to whichever split is furthest below its target size.
        split = max(targets, key=lambda k: targets[k] * total - counts[k])
        assigned[split].extend(groups[g])
        counts[split] += len(groups[g])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in assigned.items():
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{split}.csv", index=False)
        n_fake = int(df["label"].sum()) if len(df) else 0
        print(f"{split:5s}: {len(df):5d} images ({n_fake} forged, {len(df) - n_fake} real)")
    print(f"Wrote CSV files to {out}")


if __name__ == "__main__":
    main()
