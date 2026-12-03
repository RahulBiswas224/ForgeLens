"""Train the CNN on a train/val split and save the best checkpoint.

Example:
    python scripts/train.py --train-csv data/splits/casia/train.csv \
        --val-csv data/splits/casia/val.csv --epochs 10

The checkpoint with the lowest validation loss is kept, and training stops
early if validation loss has not improved for --patience epochs.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from forgelens import config
from forgelens.deep.dataset import ForgeryCsvDataset
from forgelens.deep.model import SUPPORTED_ARCHS, build_model, get_transform, save_checkpoint
from forgelens.metrics import binary_metrics
from forgelens.plots import training_curves
from forgelens.utils import get_device, setup_logging, set_seed, ensure_dir
import logging

log = logging.getLogger("forgelens")


def run_epoch(model, loader, loss_fn, device, optimiser=None):
    """One pass over the data. Trains if an optimiser is given, otherwise only evaluates."""
    training = optimiser is not None
    model.train(training)
    total_loss, n = 0.0, 0
    labels, probs = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x).squeeze(1)
            loss = loss_fn(logits, y)
            if training:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            labels.extend(y.cpu().numpy().tolist())
            probs.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    return total_loss / max(n, 1), np.array(labels), np.array(probs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--arch", default="efficientnet_b0", choices=SUPPORTED_ARCHS)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-pretrained", action="store_true", help="start from random weights")
    ap.add_argument("--device", default=None, help="cpu or cuda (auto by default)")
    ap.add_argument("--workers", type=int, default=0, help="data loader workers (0 is safest on Windows)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(config.DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    setup_logging()
    set_seed(args.seed)
    device = get_device(args.device)
    log.info("Training %s on %s", args.arch, device)

    train_ds = ForgeryCsvDataset(args.train_csv, get_transform(train=True))
    val_ds = ForgeryCsvDataset(args.val_csv, get_transform(train=False))
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # Weight the forged class so an unbalanced dataset does not bias the model.
    n_pos = int(train_ds.df["label"].sum())
    n_neg = len(train_ds.df) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)

    history, best_loss, bad_epochs = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        tr_loss, _, _ = run_epoch(model, train_dl, loss_fn, device, optimiser)
        va_loss, y, p = run_epoch(model, val_dl, loss_fn, device)
        m = binary_metrics(y, p, 0.5)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "val_acc": m["accuracy"], "val_f1": m["f1"], "val_auc": m["auc"]})
        log.info("epoch %2d  train loss %.4f  val loss %.4f  val F1 %.3f  val AUC %.3f",
                 epoch, tr_loss, va_loss, m["f1"], m["auc"])

        if va_loss < best_loss:
            best_loss, bad_epochs = va_loss, 0
            save_checkpoint(model, args.arch, args.out,
                            extra={"epoch": epoch, "val_loss": va_loss, "train_csv": args.train_csv})
            log.info("  saved a new best model to %s", args.out)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                log.info("Validation loss has not improved for %d epochs, stopping.", args.patience)
                break

    log_df = pd.DataFrame(history)
    ensure_dir(config.TABLES_DIR)
    log_df.to_csv(config.TABLES_DIR / "training_log.csv", index=False)
    training_curves(log_df, config.FIGURES_DIR / "training_curves.png")
    log.info("Done. Best validation loss %.4f. Curves saved to results/figures/training_curves.png", best_loss)
    log.info("Next step: python scripts/tune_fusion.py --val-csv %s", args.val_csv)


if __name__ == "__main__":
    main()
