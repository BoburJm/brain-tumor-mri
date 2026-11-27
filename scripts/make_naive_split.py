"""RQ3: the naive split that a typical study would use (Report 1, Section 6.3; decision D10).

    python scripts/make_naive_split.py   -> data/splits/naive_split_seed42.csv

All 3,264 distributed files, duplicates included, labels as distributed, split at image level
70/15/15, stratified by class, seed 42 - no de-duplication and no scan groups.
For every val/test image two flags record whether its duplicate cluster (dup_id) or its scan
group (scan_group, Stage 1 same-scan rule) also occurs in the naive training subset.
The official split file data/splits/split_seed42.csv is not touched.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import ROOT  # noqa: E402

SEED = 42


def main():
    meta = pd.read_csv(ROOT / "data/metadata/image_metadata_groups.csv")
    df = meta[["path", "cls", "split", "dup_id", "scan_group"]].rename(
        columns={"cls": "label", "split": "origin_folder"})
    tr, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=SEED)
    df["subset"] = "train"
    df.loc[va.index, "subset"] = "val"
    df.loc[te.index, "subset"] = "test"

    train = df[df.subset == "train"]
    dup_train, grp_train = set(train.dup_id), set(train.scan_group)
    df["dup_in_train"] = df.dup_id.isin(dup_train) & (df.subset != "train")
    df["group_in_train"] = df.scan_group.isin(grp_train) & (df.subset != "train")

    out = ROOT / "data/splits/naive_split_seed42.csv"
    df.to_csv(out, index=False)
    print(df.groupby(["subset", "label"]).size().unstack())
    te = df[df.subset == "test"]
    print(f"naive test: {len(te)} images, duplicate in train: {te.dup_in_train.sum()} "
          f"({te.dup_in_train.mean():.1%}), same scan group in train: {te.group_in_train.sum()} "
          f"({te.group_in_train.mean():.1%}) -> {out}")


if __name__ == "__main__":
    main()
