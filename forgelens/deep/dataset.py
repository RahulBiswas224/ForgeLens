"""Dataset that reads a split CSV (columns: path, label)."""
import pandas as pd
import torch
from torch.utils.data import Dataset

from forgelens.utils import open_image, project_path


class ForgeryCsvDataset(Dataset):
    """label 0 = real, label 1 = forged."""

    def __init__(self, csv_path, transform):
        self.df = pd.read_csv(csv_path)
        missing = {"path", "label"} - set(self.df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = open_image(project_path(row["path"]))
        return self.transform(img), torch.tensor(float(row["label"]))
