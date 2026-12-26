"""Has the behaviour changed since training? Run: python -m fraud.monitor"""

import numpy as np
import pandas as pd

from fraud.features import FEATURES, add_features
from fraud.train import load, split


def psi(old: pd.Series, new: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. Below 0.1 is stable, above 0.25 is a clear change."""
    if old.nunique() > bins:
        edges = np.unique(old.quantile(np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        old, new = pd.cut(old, edges), pd.cut(new, edges)
    p = old.value_counts(normalize=True, sort=False, dropna=False)
    q = new.value_counts(normalize=True, sort=False, dropna=False)
    p, q = p.align(q, fill_value=0)
    p, q = p.clip(lower=1e-4), q.clip(lower=1e-4)
    return float(((q - p) * np.log(q / p)).sum())


def main():
    train, _, test = split(add_features(load()))
    for name in FEATURES:
        score = psi(train[name], test[name])
        status = "ok" if score < 0.1 else "watch" if score < 0.25 else "CHANGED"
        print(f"{name:18} PSI {score:.3f}  {status}")


if __name__ == "__main__":
    main()
