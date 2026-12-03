"""Experiment E8: how long does each stage take per image?

Runs the full analysis (with Grad-CAM) on a sample of images and averages
the time of every stage. The first image is a warm-up and is not counted.

Example:
    python scripts/timing.py --csv data/splits/casia/test.csv --n 30
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from forgelens import config
from forgelens.pipeline import ForgeLensPipeline
from forgelens.utils import ensure_dir, open_image, project_path, setup_logging


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--model", default=str(config.DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    setup_logging()
    pipe = ForgeLensPipeline(model_path=args.model)
    paths = pd.read_csv(args.csv)["path"].sample(n=args.n + 1, replace=True, random_state=0).tolist()

    pipe.analyze(open_image(project_path(paths[0])))          # warm-up, not counted
    runs = []
    for p in paths[1:]:
        result = pipe.analyze(open_image(project_path(p)), heatmap=True)
        runs.append(result.timings_ms)

    table = pd.DataFrame(runs).fillna(0.0)
    summary = pd.DataFrame({"mean_ms": table.mean(), "std_ms": table.std()})
    summary.loc["TOTAL"] = [table.sum(axis=1).mean(), table.sum(axis=1).std()]

    ensure_dir(config.TABLES_DIR)
    summary.to_csv(config.TABLES_DIR / "timing.csv")
    print(summary.round(1).to_string())
    print(f"\nSaved to {config.TABLES_DIR / 'timing.csv'}  (measured on {pipe.device})")


if __name__ == "__main__":
    main()
