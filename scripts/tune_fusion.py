"""Choose the fusion weight and the decision thresholds on the validation set.

The classical scores are rough heuristics, so a threshold of 0.5 means
nothing for them. This script scores the validation images, finds the
weight and thresholds with the best F1, and saves them to models/fusion.json.
The test set is never used here.

Example:
    python scripts/tune_fusion.py --val-csv data/splits/casia/val.csv
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgelens import config, fusion
from forgelens.evaluation import score_dataframe
from forgelens.metrics import best_threshold
from forgelens.pipeline import ForgeLensPipeline
from forgelens.utils import setup_logging

log = logging.getLogger("forgelens")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--model", default=str(config.DEFAULT_MODEL_PATH))
    ap.add_argument("--out", default=str(config.FUSION_PATH))
    ap.add_argument("--limit", type=int, default=None, help="only use this many images (for quick tests)")
    args = ap.parse_args()

    setup_logging()
    pipe = ForgeLensPipeline(model_path=args.model)
    df = score_dataframe(args.val_csv, pipe, limit=args.limit)
    if df.empty:
        sys.exit("No validation images could be scored.")

    y = df["label"].to_numpy()
    if pipe.has_cnn:
        settings = fusion.tune(y, df["classical"], df["cnn"])
    else:
        t, f1 = best_threshold(y, df["classical"])
        settings = {"w_classical": config.DEFAULT_CLASSICAL_WEIGHT,
                    "thresholds": {"classical": t, "fusion": t}, "val_f1_fusion": f1}
        log.warning("No CNN checkpoint found, so only the classical threshold was tuned.")

    # Single-module thresholds, used when you report each module on its own.
    for name in ("ela", "noise", "copy_move"):
        settings["thresholds"][name], _ = best_threshold(y, df[name])
    settings["val_images"] = int(len(df))

    fusion.save_fusion(settings, args.out)
    log.info("Saved %s", args.out)
    log.info("  classical weight w = %.2f", settings["w_classical"])
    for name, t in settings["thresholds"].items():
        log.info("  threshold %-10s %.3f", name, t)


if __name__ == "__main__":
    main()
