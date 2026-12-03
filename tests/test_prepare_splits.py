import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_splits.py"


def test_groups_never_cross_splits(tmp_path):
    root = tmp_path / "ds"
    for sub in ("real", "fake"):
        (root / sub).mkdir(parents=True)
    # 20 source ids, each with one real and two fake images
    for i in range(20):
        Image.new("RGB", (8, 8)).save(root / "real" / f"src{i:03d}_a.jpg")
        for j in range(2):
            Image.new("RGB", (8, 8)).save(root / "fake" / f"src{i:03d}_edit{j}.jpg")

    out = tmp_path / "splits"
    subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), "--out", str(out),
                    "--group-regex", r"(src\d{3})"], check=True, capture_output=True)

    groups = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(out / f"{split}.csv")
        groups[split] = set(df["group"])
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])
    assert sum(len(g) for g in groups.values()) == 20
