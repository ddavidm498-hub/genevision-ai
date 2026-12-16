from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def create_grouped_splits(
    df: pd.DataFrame,
    group_col: str = "chrom",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if group_col not in df.columns:
        raise ValueError(f"Missing grouping column '{group_col}' for leakage-free split.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df["label"], groups=df[group_col]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df[group_col]).intersection(set(test_df[group_col]))
    assert len(overlap) == 0, f"Leakage detected across groups: {overlap}"
    return train_df, test_df


def generate_pilot_dataset(n_samples: int = 600, seq_len: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    chroms = [f"chr{i}" for i in range(1, 11)]
    rows = []

    for i in range(n_samples):
        label = i % 2
        chrom = chroms[i % len(chroms)]
        if label == 1:
            bases = rng.choice(["A", "C", "G", "T"], size=seq_len, p=[0.20, 0.30, 0.30, 0.20])
            seq = "".join(bases)
            seq = seq[:70] + "TATAAA" + seq[76:]
        else:
            bases = rng.choice(["A", "C", "G", "T"], size=seq_len, p=[0.28, 0.22, 0.22, 0.28])
            seq = "".join(bases)

        rows.append(
            {
                "seq_id": f"pilot_{i:04d}",
                "chrom": chrom,
                "start": i * 500,
                "end": i * 500 + seq_len,
                "strand": "+",
                "sequence": seq,
                "label": label,
                "organism": "Homo sapiens (pilot)",
                "assembly": "GRCh38",
                "source": "synthetic_pilot",
            }
        )
    return pd.DataFrame(rows)
