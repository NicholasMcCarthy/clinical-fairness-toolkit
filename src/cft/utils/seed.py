from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed all randomness used by this project.

    Note: scikit-learn models should also receive `random_state=seed`.
    """

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
