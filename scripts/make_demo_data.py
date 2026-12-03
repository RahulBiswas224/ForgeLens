"""Build a small synthetic forgery dataset so you can try the whole project
without downloading anything.

It cuts crops out of the sample photos that ship with scikit-image, then
makes two kinds of fakes:
  * splice:     a patch from a different photo is pasted in
  * copy-move:  a patch from the same photo is pasted somewhere else

IMPORTANT: this data is only for checking that the code runs. Results on it
mean nothing for your report. Use CASIA, CoMoFoD and friends for that (see
docs/dataset_guide.md).

Crops from the same source photo always stay in the same split, so the
validation and test sets never contain pictures the model has already seen.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from skimage import data as skdata

from forgelens import config

BASES = ["astronaut", "camera", "chelsea", "coffee", "rocket", "coins", "brick", "grass",
         "gravel", "moon", "clock", "hubble_deep_field", "immunohistochemistry", "retina",
         "colorwheel"]
SIZE = 320


def load_base(name):
    arr = getattr(skdata, name)()
    if arr.dtype != np.uint8:
        return None
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return Image.fromarray(arr[:, :, :3])


def random_crop(img, rng):
    w, h = img.size
    side = int(min(w, h) * rng.uniform(0.55, 0.9))
    x = rng.randint(0, w - side)
    y = rng.randint(0, h - side)
    return img.crop((x, y, x + side, y + side)).resize((SIZE, SIZE), Image.LANCZOS)


def feathered_paste(canvas, patch, x, y):
    """Paste with softly blurred edges so the seam is not a hard rectangle."""
    alpha = Image.new("L", patch.size, 0)
    inner = Image.new("L", (patch.width - 6, patch.height - 6), 255)
    alpha.paste(inner, (3, 3))
    alpha = alpha.filter(ImageFilter.GaussianBlur(1.5))
    canvas.paste(patch, (x, y), alpha)


def make_splice(crop, donor_crop, rng):
    s = rng.randint(60, 120)
    px, py = rng.randint(0, SIZE - s), rng.randint(0, SIZE - s)
    patch = donor_crop.crop((px, py, px + s, py + s)).resize((s, s), Image.BICUBIC)
    x, y = rng.randint(0, SIZE - s), rng.randint(0, SIZE - s)
    out = crop.copy()
    feathered_paste(out, patch, x, y)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[y:y + s, x:x + s] = 255
    return out, mask


def make_copy_move(crop, rng):
    s = rng.randint(60, 110)
    for _ in range(50):                      # find a destination that is clearly elsewhere
        sx, sy = rng.randint(0, SIZE - s), rng.randint(0, SIZE - s)
        dx, dy = rng.randint(0, SIZE - s), rng.randint(0, SIZE - s)
        if abs(sx - dx) + abs(sy - dy) > s:
            break
    patch = crop.crop((sx, sy, sx + s, sy + s))
    out = crop.copy()
    feathered_paste(out, patch, dx, dy)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[dy:dy + s, dx:dx + s] = 255
    return out, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/demo", help="where to write images")
    ap.add_argument("--splits-out", default="data/splits/demo", help="where to write the CSV splits")
    ap.add_argument("--per-base", type=int, default=10, help="real and fake images made per source photo")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = config.ROOT / args.out
    for sub in ("real", "fake", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    bases = {n: load_base(n) for n in BASES}
    bases = {n: im for n, im in bases.items() if im is not None}
    names = list(bases)
    rng.shuffle(names)
    n_val = max(1, len(names) // 5)
    n_test = max(1, len(names) // 5)
    split_of = {}
    for i, n in enumerate(names):
        split_of[n] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    rows = []
    for name in names:
        split = split_of[name]
        donors = [n for n in names if n != name and split_of[n] == split] or [n for n in names if n != name]
        for i in range(args.per_base):
            crop = random_crop(bases[name], rng)
            real_path = out / "real" / f"{name}_{i:02d}.jpg"
            crop.save(real_path, "JPEG", quality=90)
            rows.append((real_path, 0, "", name, "real", split))

            if i % 2 == 0:
                donor = random_crop(bases[rng.choice(donors)], rng)
                fake, mask = make_splice(crop, donor, rng)
                kind = "splice"
            else:
                fake, mask = make_copy_move(crop, rng)
                kind = "copy_move"
            fake_path = out / "fake" / f"{name}_{i:02d}_{kind}.jpg"
            mask_path = out / "masks" / f"{name}_{i:02d}_{kind}.png"
            fake.save(fake_path, "JPEG", quality=90)
            Image.fromarray(mask).save(mask_path)
            rows.append((fake_path, 1, mask_path, name, kind, split))

    def rel(p):
        return str(Path(p).relative_to(config.ROOT)).replace("\\", "/") if p != "" else ""

    df = pd.DataFrame([(rel(p), lab, rel(m), g, k, s) for p, lab, m, g, k, s in rows],
                      columns=["path", "label", "mask_path", "group", "kind", "split"])
    split_dir = config.ROOT / args.splits_out
    split_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        part = df[df["split"] == split].drop(columns="split")
        part.to_csv(split_dir / f"{split}.csv", index=False)
        print(f"{split:5s}: {len(part):4d} images ({int(part['label'].sum())} forged)")
    print(f"Images in {out}\nSplits in {split_dir}")


if __name__ == "__main__":
    main()
