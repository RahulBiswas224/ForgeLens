"""Experiment E5: how do the scores hold up when the test images are degraded?

Each test image is JPEG-recompressed, shrunk, blurred or noised before it is
analysed. Thresholds stay fixed (taken from the validation set), so a drop
in F1 shows a real loss of detection ability.

Example:
    python scripts/robustness.py --test-csv data/splits/casia/test.csv --name casia
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from forgelens import config
from forgelens.evaluation import DEGRADATIONS, add_fusion, score_dataframe, _threshold
from forgelens.metrics import binary_metrics
from forgelens.pipeline import ForgeLensPipeline
from forgelens.plots import robustness_plot
from forgelens.utils import ensure_dir, setup_logging

log = logging.getLogger("forgelens")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=str(config.DEFAULT_MODEL_PATH))
    ap.add_argument("--fusion", default=str(config.FUSION_PATH))
    ap.add_argument("--conditions", nargs="+", default=list(DEGRADATIONS), choices=list(DEGRADATIONS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    setup_logging()
    pipe = ForgeLensPipeline(model_path=args.model, fusion_path=args.fusion)
    w = pipe.settings.get("w_classical", config.DEFAULT_CLASSICAL_WEIGHT)
    methods = ["classical"] + (["cnn", "fusion"] if pipe.has_cnn else [])

    rows = []
    for cond in args.conditions:
        log.info("Condition: %s", cond)
        df = add_fusion(score_dataframe(args.test_csv, pipe, DEGRADATIONS[cond], args.limit), w)
        for method in methods:
            m = binary_metrics(df["label"], df[method], _threshold(pipe.settings, method))
            rows.append({"condition": cond, "method": method, "accuracy": m["accuracy"],
                         "f1": m["f1"], "auc": m["auc"]})

    table = pd.DataFrame(rows)
    ensure_dir(config.TABLES_DIR)
    table.to_csv(config.TABLES_DIR / f"{args.name}_robustness.csv", index=False)
    robustness_plot(table, config.FIGURES_DIR / f"{args.name}_robustness.png", "f1")

    print("\nF1 under each condition:")
    print(table.pivot(index="condition", columns="method", values="f1")
          .reindex(args.conditions).round(3).to_string())
    print(f"\nSaved to {config.TABLES_DIR / (args.name + '_robustness.csv')}")


if __name__ == "__main__":
    main()
