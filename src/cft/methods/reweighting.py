from __future__ import annotations

import numpy as np
import pandas as pd


def compute_weights_group(A: pd.Series) -> np.ndarray:
    counts = A.value_counts(dropna=False)
    w = A.map(lambda a: 1.0 / counts.loc[a]).astype(float).to_numpy()
    w = w * (len(w) / np.sum(w))
    return w


def compute_weights_group_label(A: pd.Series, y: pd.Series) -> np.ndarray:
    df = pd.DataFrame({"A": A, "y": y})
    counts = df.value_counts().rename("n")

    def w_row(row) -> float:
        n = counts.loc[(row["A"], row["y"])]
        return 1.0 / float(n)

    w = df.apply(w_row, axis=1).astype(float).to_numpy()
    w = w * (len(w) / np.sum(w))
    return w
