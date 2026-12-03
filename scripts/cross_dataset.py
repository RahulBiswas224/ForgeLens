"""Experiment E6: test on datasets the model was NOT trained on.

Train and tune on one dataset, then pass several test CSVs here. The size of
the drop between the same-dataset result and the other datasets is the
honest measure of how well the detector generalises.

Example:
    python scripts/cross_dataset.py \
        --tests casia=data/splits/casia/test.csv comofod=data/splits/comofod/test.csv
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from forgelens import config
from forgelens.evaluation import add_fusion, score_dataframe, _threshold
from forgelens.metrics import binary_metrics
from forgelens.pipeline import ForgeLensPipeline
from forgelens.utils import ensure_dir, setup_logging

log = logging.getLogger("forgelens")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", nargs="+", required=True, help="pairs like name=path/to/test.csv")
    ap.add_argument("--model", default=str(config.DEFAULT_MODEL_PATH))
    ap.add_argument("--fusion", default=str(config.FUSION_PATH))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    setup_logging()
    pipe = ForgeLensPipeline(model_path=args.model, fusion_path=args.fusion)
    w = pipe.settings.get("w_classical", config.DEFAULT_CLASSICAL_WEIGHT)
    methods = ["classical"] + (["cnn", "fusion"] if pipe.has_cnn else [])

    rows = []
    for pair in args.tests:
        if "=" not in pair:
            sys.exit(f"Expected name=path, got '{pair}'")
        name, csv = pair.split("=", 1)
        log.info("Scoring %s", name)
        df = add_fusion(score_dataframe(csv, pipe, limit=args.limit), w)
        for method in methods:
            m = binary_metrics(df["label"], df[method], _threshold(pipe.settings, method))
            rows.append({"test_set": name, "method": method, "f1": m["f1"], "auc": m["auc"],
                         "accuracy": m["accuracy"], "images": len(df)})

    table = pd.DataFrame(rows)
    ensure_dir(config.TABLES_DIR)
    table.to_csv(config.TABLES_DIR / "cross_dataset.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(f"\nSaved to {config.TABLES_DIR / 'cross_dataset.csv'}")


if __name__ == "__main__":
    main()
