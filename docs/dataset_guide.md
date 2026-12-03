# Dataset guide

## The demo data (for testing only)

```
python scripts/make_demo_data.py
```

Builds about 300 small synthetic images from the sample photos that ship with scikit-image and writes
split CSVs to `data/splits/demo/`. It exists so you can check that the code runs. A network trained on
it from scratch will not learn much, and numbers from it mean nothing for a report.

## Real datasets for your results

| Dataset | Content | Used for |
|---|---|---|
| CASIA v2.0 | Spliced and copy-move images, authentic images | Training and the main test |
| CoMoFoD | Copy-move images with post-processing | Cross-dataset and robustness tests |
| Columbia Splicing | Uncompressed spliced images | Extra splicing test |
| 140k Real and Fake Faces (Kaggle) | Real faces and AI-generated faces | Synthetic face experiments |
| FaceForensics++ | Real and manipulated face videos | Frames for face deepfakes (optional) |

Download them from their official pages or from Kaggle and check each licence. Use them for study only.

## Arranging a dataset

`prepare_splits.py` expects one folder per dataset with two sub-folders:

```
data/raw/casia/
    real/    authentic images
    fake/    tampered images
```

Folder names differ between downloads (CASIA v2, for example, separates authentic and tampered images
into their own folders), so copy or link the files into `real/` and `fake/`.

## Making the splits

```
python scripts/prepare_splits.py --root data/raw/casia --out data/splits/casia
```

This writes `train.csv`, `val.csv` and `test.csv` (70 / 15 / 15 by default).

### Avoiding data leakage

If several images were made from the same source photo, they must not be spread across train and test.
Pass a regular expression that captures a source id from the file name, and all images with the same id
stay together:

```
python scripts/prepare_splits.py --root data/raw/casia --out data/splits/casia --group-regex "(\d{5})"
```

If you cannot extract a source id, the script groups by file name, which is weaker. Say so in your
report's limitations.

### Ground-truth masks (optional)

If your dataset ships masks, pass `--mask-dir path/to/masks` (and `--mask-suffix _gt` if the mask names
carry a suffix). The CSV then has a `mask_path` column you can use for IoU and Dice.

## CSV format

| Column | Meaning |
|---|---|
| `path` | Image path, relative to the repository root or absolute |
| `label` | 0 for real, 1 for forged |
| `mask_path` | Optional ground-truth mask |
| `group` | The group used for splitting |
