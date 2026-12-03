"""Model zoo for the challenger study (fixed hyper-parameters, no tuning).

All models expose ``fit_predict(X_train, y_train, X_tests, seed) -> list[scores]``.
Classifiers return P(net_ex > 0); regressors return predicted net_ex.
Fitted models are kept in memory only (TabPFN checkpoints are large) and freed
after predicting.
"""

from __future__ import annotations

import gc
import warnings

import numpy as np

warnings.filterwarnings("ignore", message="X does not have valid feature names")

LGBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)
LR_C = 1.0
TABPFN_DEVICE = "cuda"


def _lr(seed: int):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=LR_C, max_iter=5000, random_state=seed),
    )


def _lgbm_clf(seed: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, **LGBM_PARAMS)


def _tabpfn(kind: str, seed: int):
    from src.research.ml.tabpfn_env import activate

    activate()
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    cls = TabPFNClassifier if kind == "clf" else TabPFNRegressor
    return cls.create_default_for_version(
        ModelVersion.V3_5, device=TABPFN_DEVICE, random_state=seed
    )


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


MODELS = {
    "LR": ("clf", _lr),
    "LGBM": ("clf", _lgbm_clf),
    "TabPFN": ("clf", lambda s: _tabpfn("clf", s)),
    "TabPFN_reg": ("reg", lambda s: _tabpfn("reg", s)),
}


def is_regressor(name: str) -> bool:
    return MODELS[name][0] == "reg"


def fit_predict(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_tests: list[np.ndarray],
    seed: int = 0,
) -> list[np.ndarray]:
    kind, factory = MODELS[name]
    m = factory(seed)
    X_train = np.asarray(X_train, dtype=np.float32)
    if kind == "clf":
        y = np.asarray(y_train).astype(int)
        if len(np.unique(y)) < 2:
            out = [np.full(len(x), float(y.mean())) for x in X_tests]
        else:
            m.fit(X_train, y)
            out = [
                (
                    m.predict_proba(np.asarray(x, dtype=np.float32))[:, 1]
                    if len(x)
                    else np.array([])
                )
                for x in X_tests
            ]
    else:
        m.fit(X_train, np.asarray(y_train, dtype=np.float32))
        out = [
            (
                np.asarray(m.predict(np.asarray(x, dtype=np.float32)), float)
                if len(x)
                else np.array([])
            )
            for x in X_tests
        ]
    del m
    if name.startswith("TabPFN"):
        _free_gpu()
    return out
