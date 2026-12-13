"""Model pipeline definitions.

Every model gets the SAME preprocessing (cloned, so each is fitted separately,
and only ever on the training split):

    clean_input  ->  ColumnTransformer  ->  classifier
                     |- numeric:      median imputer (+ missing indicators) -> StandardScaler
                     |- categorical:  constant "missing" imputer -> OneHotEncoder(ignore unknown)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def clean_input(df: pd.DataFrame) -> pd.DataFrame:
    """Make any input (training data, a dashboard form, an uploaded CSV) model-ready:
    keep only feature columns (missing ones are added as NaN), numbers -> float,
    categories -> plain object strings with np.nan for missing."""
    out = pd.DataFrame(index=df.index)
    for col in config.NUMERIC_FEATURES:
        values = df[col] if col in df.columns else np.nan
        out[col] = pd.to_numeric(values, errors="coerce").astype(float)
    for col in config.CATEGORICAL_FEATURES:
        values = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        values = pd.Series(values, index=df.index).astype(object)
        out[col] = values.where(pd.notna(values), np.nan).map(
            lambda v: v if (isinstance(v, float) and np.isnan(v)) else str(v)).astype(object)
    return out


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])


def make_pipeline(classifier) -> Pipeline:
    return Pipeline([
        ("clean", FunctionTransformer(clean_input)),
        ("prep", build_preprocessor()),
        ("model", clone(classifier)),
    ])


def logistic_baseline() -> Pipeline:
    return make_pipeline(LogisticRegression(max_iter=2000, random_state=config.SEED))


def gradient_boosting(learning_rate: float = 0.05, max_depth=None,
                      max_iter: int = 300) -> Pipeline:
    return make_pipeline(HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_depth=max_depth, max_iter=max_iter,
        early_stopping=False, random_state=config.SEED))


# Small, explicit hyper-parameter grid - tuned on the VALIDATION split only.
HGB_GRID = [
    {"learning_rate": lr, "max_depth": md, "max_iter": 300}
    for lr in (0.05, 0.1) for md in (3, 6, None)
]


def persistence_scores(df: pd.DataFrame) -> np.ndarray:
    """Naive rule: 'tomorrow is a poor solar day if today was one' (< 3.5 kWh/m2).
    If today's energy is unknown, the rule cannot fire -> score 0 (no alert)."""
    today = pd.to_numeric(df["energy_kwh"], errors="coerce")
    return (today < config.POOR_DAY_KWH).astype(float).to_numpy()
