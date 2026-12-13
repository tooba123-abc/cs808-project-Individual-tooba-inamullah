"""Input validation + scoring helpers for the Live Scoring view (tested in tests/)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

ALERT = "ALERT: poor solar day likely tomorrow"
NO_ALERT = "normal solar day expected"


def validate_inputs(df: pd.DataFrame, known_stations=None) -> tuple[pd.DataFrame, list[str]]:
    """Return (cleaned copy, list of human-readable warnings).
    Out-of-range numbers are set to NaN (the pipeline then imputes them) - never guessed."""
    df = df.copy()
    warnings: list[str] = []
    missing_cols = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        warnings.append(f"Missing columns treated as unknown (NaN): {', '.join(missing_cols)}")
        for c in missing_cols:
            df[c] = np.nan
    for col, (lo, hi) in config.FEATURE_BOUNDS.items():
        values = pd.to_numeric(df[col], errors="coerce")
        not_numeric = df[col].notna() & values.isna()
        bad = values.notna() & ((values < lo) | (values > hi))
        if not_numeric.any():
            warnings.append(f"{col}: {int(not_numeric.sum())} non-numeric value(s) treated as missing")
        if bad.any():
            warnings.append(f"{col}: {int(bad.sum())} value(s) outside valid range [{lo}, {hi}] "
                            "were treated as missing")
        df[col] = values.where(~bad, np.nan)
    for col in config.NUMERIC_FEATURES:
        n_missing = int(df[col].isna().sum())
        if n_missing and col not in missing_cols:
            warnings.append(f"{col}: {n_missing} missing value(s) - the model uses the training "
                            "median instead (less reliable)")
    if known_stations is not None:
        unseen = sorted(set(df["station_name"].dropna().astype(str)) - set(known_stations))
        if unseen:
            warnings.append(f"Unseen station(s) {unseen}: the station effect is ignored and the "
                            "prediction is outside the validated scope")
    return df, warnings


def score(bundle: dict, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Probability of a poor solar day tomorrow + decision label, from the SAVED pipeline."""
    thr = bundle["threshold"] if threshold is None else threshold
    proba = bundle["pipeline"].predict_proba(df)[:, 1]
    return pd.DataFrame({
        "probability_poor_tomorrow": proba,
        "decision": np.where(proba >= thr, ALERT, NO_ALERT),
    }, index=df.index)
