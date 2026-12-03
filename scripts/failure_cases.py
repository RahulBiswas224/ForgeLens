"""Experiment E9: look at the images the detector got wrong.

Reads the scores file written by evaluate.py, picks the most confident
false alarms and the most confident misses, and saves a picture for each
(image, ELA map and heatmap or mask). It also writes a CSV with an empty
"reason" column. Fill that in by hand: explaining WHY each one failed is
the valuable part of this experiment.

Example:
    python scripts/failure_cases.py --scores results/tables/casia_scores.csv --k 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forgelens import config
from forgelens.fusion import threshold_for
from forgelens.pipeline import ForgeLensPipeline
from forgelens.utils import ensure_dir, open_image, project_path, setup_logging


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, help="CSV written by evaluate.py")
    ap.add_argument("--k", type=int, default=5, help="cases to save for each kind of error")
    ap.add_argument("--model", default=str(config.DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    setup_logging()
    pipe = ForgeLensPipeline(model_path=args.model)
    mode = "fusion" if pipe.has_cnn else "classical"
    col = mode
    df = pd.read_csv(args.scores)
    t = threshold_for(pipe.settings, mode)
    df["pred"] = (df[col] >= t).astype(int)
    df["margin"] = (df[col] - t).abs()

    false_pos = df[(df["label"] == 0) & (df["pred"] == 1)].nlargest(args.k, "margin")
    false_neg = df[(df["label"] == 1) & (df["pred"] == 0)].nlargest(args.k, "margin")
    out_dir = ensure_dir(config.FAILURE_DIR)

    records = []
    for kind, frame in (("false_alarm", false_pos), ("missed_forgery", false_neg)):
        for i, row in enumerate(frame.itertuples(index=False), start=1):
            img = open_image(project_path(row.path))
            res = pipe.analyze(img, mode=mode, threshold=t)
            evidence = res.heatmap if res.heatmap is not None else res.copy_move_image

            fig, axes = plt.subplots(1, 3, figsize=(9, 3))
            for ax, im, title in zip(axes, (res.original, res.ela_image, evidence),
                                     ("image", "ELA map", "heatmap" if res.heatmap is not None else "copy-move")):
                ax.imshow(im)
                ax.set_title(title, fontsize=9)
                ax.axis("off")
            fig.suptitle(f"{kind} | true={'forged' if row.label else 'real'} | "
                         f"score={getattr(row, col):.2f} (threshold {t:.2f})", fontsize=10)
            name = f"{kind}_{i:02d}.png"
            fig.tight_layout()
            fig.savefig(out_dir / name, dpi=130)
            plt.close(fig)
            records.append({"file": name, "kind": kind, "image": row.path,
                            "score": getattr(row, col), "reason": ""})

    pd.DataFrame(records).to_csv(out_dir / "failure_cases.csv", index=False)
    print(f"Saved {len(records)} cases to {out_dir}")
    print("Open failure_cases.csv and write a short reason for each one.")


if __name__ == "__main__":
    main()
