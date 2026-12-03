"""Experiments E1 to E4: compare methods on a test split and run the ablation.

Writes, with --name casia as an example:
    results/tables/casia_scores.csv      raw scores for every image
    results/tables/casia_methods.csv     accuracy, precision, recall, F1, AUC per method
    results/tables/casia_ablation.csv    what happens when one module is removed
    results/figures/casia_roc.png        ROC curves
    results/figures/casia_confusion.png  confusion matrix of the main method

Example:
    python scripts/evaluate.py --test-csv data/splits/casia/test.csv --name casia
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from forgelens import config
from forgelens.evaluation import ablation_table, add_fusion, methods_table, score_dataframe
from forgelens.pipeline import ForgeLensPipeline
from forgelens.plots import confusion_matrix_plot, roc_plot
from forgelens.utils import ensure_dir, setup_logging

log = logging.getLogger("forgelens")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--name", required=True, help="label used in the output file names")
    ap.add_argument("--model", default=str(config.DEFAULT_MODEL_PATH))
    ap.add_argument("--fusion", default=str(config.FUSION_PATH))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    setup_logging()
    pipe = ForgeLensPipeline(model_path=args.model, fusion_path=args.fusion)
    settings = pipe.settings
    if not settings.get("thresholds"):
        log.warning("models/fusion.json not found. Using a default threshold of 0.5 for every method. "
                    "Run scripts/tune_fusion.py on the validation set first for fair numbers.")

    df = score_dataframe(args.test_csv, pipe, limit=args.limit)
    if df.empty:
        sys.exit("No test images could be scored.")
    df = add_fusion(df, settings.get("w_classical", config.DEFAULT_CLASSICAL_WEIGHT))

    ensure_dir(config.TABLES_DIR)
    df.to_csv(config.TABLES_DIR / f"{args.name}_scores.csv", index=False)

    methods = methods_table(df, settings)
    methods.to_csv(config.TABLES_DIR / f"{args.name}_methods.csv", index=False)
    ablation = ablation_table(df, settings)
    if not ablation.empty:
        ablation.to_csv(config.TABLES_DIR / f"{args.name}_ablation.csv", index=False)

    columns = {n: df[n] for n in ("ela", "noise", "copy_move", "classical", "cnn", "fusion")
               if df[n].notna().all()}
    roc_plot(df["label"].to_numpy(), columns, config.FIGURES_DIR / f"{args.name}_roc.png")
    main_row = methods[methods["method"] == ("fusion" if pipe.has_cnn else "classical")].iloc[0]
    confusion_matrix_plot(main_row["tp"], main_row["fp"], main_row["tn"], main_row["fn"],
                          f"{main_row['method']} on {args.name}",
                          config.FIGURES_DIR / f"{args.name}_confusion.png")

    pd.set_option("display.width", 140)
    print("\nMethod comparison (thresholds from the validation set):")
    print(methods[["method", "threshold", "accuracy", "precision", "recall", "f1", "auc"]]
          .round(3).to_string(index=False))
    if not ablation.empty:
        print("\nAblation:")
        print(ablation.round(3).to_string(index=False))
    print(f"\nTables are in {config.TABLES_DIR}, figures in {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
