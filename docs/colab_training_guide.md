# Training on Google Colab (step by step)

Training on a laptop CPU is slow. Google Colab gives you a free GPU, which is usually enough for this
project. There is a ready-made notebook, `notebooks/train_on_colab.ipynb`, that follows these steps.
This guide explains what each step does and what can go wrong.

Free GPU availability and session length change from time to time, so treat the limits below as
"expect something like this", not as guarantees.

## Before you start

1. A Google account with some free space in Google Drive.
2. The project zip (`forgelens-phase1.zip`).
3. A dataset, for example CASIA v2.0. Either:
   - download it on your computer and upload its zip to Drive, or
   - download it straight into Colab with the Kaggle command line tool (needs a free Kaggle account).

## Step 1: Put the project on Drive

1. In Drive, create a folder called `forgelens`.
2. Upload `forgelens-phase1.zip` into it.
3. Upload your dataset zip there too if you are not using Kaggle.

## Step 2: Open the notebook and turn on the GPU

1. Upload `notebooks/train_on_colab.ipynb` to Colab (File, then Upload notebook), or open it from Drive.
2. Runtime, then Change runtime type, then choose a **GPU**.
3. Run the first cell. It should print a GPU name. If it says no GPU, the runtime type was not saved.

## Step 3: Connect Drive and unpack the project

The notebook mounts Drive, unzips the project into Colab's local disk (`/content`) and installs the few
packages Colab does not already have. Colab already includes PyTorch, so the notebook does not reinstall it.

Work on the local disk, not directly on Drive. Reading thousands of small images from Drive is much slower.

## Step 4: Get the dataset in place

Pick one way and edit the matching cell:

**From Kaggle**
1. On kaggle.com, open your account settings and choose "Create new API token". This downloads `kaggle.json`.
2. Upload `kaggle.json` when the notebook asks.
3. On the dataset page copy the `owner/dataset-name` part of the URL into the cell.

**From a zip on Drive**
Set the path to your dataset zip and let the cell unzip it into `data/raw/`.

Then arrange the files as the project expects:

```
data/raw/casia/real/    authentic images
data/raw/casia/fake/    tampered images
```

Every download is laid out differently, so this step is usually a few lines of `mv` or `cp` that you write
after looking at the folder. The notebook prints the folder tree to help.

## Step 5: Build the splits

```
python scripts/prepare_splits.py --root data/raw/casia --out data/splits/casia
```

If your file names carry a source id, add `--group-regex` so images from the same source stay in the same
split (see `docs/dataset_guide.md`). This matters: without it the results can look better than they are.

## Step 6: Train

```
python scripts/train.py --train-csv data/splits/casia/train.csv \
    --val-csv data/splits/casia/val.csv --epochs 10 --batch-size 32 --device cuda --workers 2
```

- The first run downloads the pretrained weights, so Colab needs internet (it has it).
- Training stops early if validation loss stops improving.
- If you run out of GPU memory, lower `--batch-size` to 16.
- To survive a disconnect, save the checkpoint straight to Drive:
  `--out /content/drive/MyDrive/forgelens/best.pt`. Then copy it to `models/best.pt` for the next steps.
- Watch `val F1` and `val AUC` in the log. If both stay near 0.5 for several epochs, check your splits and
  labels before blaming the model.

## Step 7: Tune, evaluate, test robustness

```
python scripts/tune_fusion.py --val-csv data/splits/casia/val.csv
python scripts/evaluate.py   --test-csv data/splits/casia/test.csv --name casia
python scripts/robustness.py --test-csv data/splits/casia/test.csv --name casia
python scripts/timing.py     --csv data/splits/casia/test.csv --n 30
python scripts/failure_cases.py --scores results/tables/casia_scores.csv --k 5
```

For the cross-dataset experiment, prepare a second dataset (for example CoMoFoD) with
`prepare_splits.py`, then run `scripts/cross_dataset.py` as shown in `docs/experiments.md`.

Run timing on the machine you will use for the demo. A Colab GPU time is not your laptop's time. State which
device each number was measured on.

## Step 8: Save everything before the session ends

Colab's local disk is wiped when the session ends. The last cell of the notebook copies these to Drive:

- `models/best.pt` and `models/fusion.json` (needed by the dashboard)
- `results/` (tables, figures, failure cases)

Download them, then put them back into the same folders on your own computer. After that
`streamlit run app.py` uses your trained model.

## Common problems

| Problem | Likely cause and fix |
|---|---|
| "No GPU" printed | Runtime type not set to GPU. Change it and run again. |
| Out of memory | Lower `--batch-size` to 16 or 8. |
| Training very slow | Data is being read from Drive. Copy it to `/content` first. |
| Validation F1 stuck near 0.5 | Labels swapped, folders wrong, or a leaky or tiny split. Look at a few images and the CSV. |
| Session disconnected | Use `--out` on Drive, then rerun from the last good checkpoint. |
| `No module named ...` | Run the install cell again after a runtime restart. |
| Dashboard still says "No trained CNN" | `best.pt` is not in `models/` on your computer. |
