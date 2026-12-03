"""Build the TabPFN-challenger event dataset (features + frozen-execution labels).

Run from the repo root:  python scripts/research/ml/build_ml_dataset.py
Writes data/research/ml/challenger_dataset.parquet (git-ignored data dir).
"""

import os
import sys

sys.path.insert(0, os.getcwd())

from src.research.ml.dataset import OUT_PATH, build  # noqa: E402


def main() -> None:
    df = build(verbose=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print("wrote", OUT_PATH, df.shape)


if __name__ == "__main__":
    main()
