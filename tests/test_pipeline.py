"""Automated verification suite.

Run from the repository root AFTER `python src/prepare.py` and `python src/train.py`:

    pytest

Groups:
  A. Unit tests of the cleaning / SQL / feature logic on tiny hand-made data
  B. Schema & data-contract checks on outputs/features.sqlite
  C. Split & leakage checks
  D. End-to-end smoke tests of the saved model artifact, the dashboard helpers and the logs
"""
from __future__ import annotations

import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.dashboard_utils import ALERT, NO_ALERT, score, validate_inputs
from src.evaluation import metrics_at_threshold
from src.modeling import clean_input
from src.prepare import (add_time_features, apply_contract, find_raw_files, load_features,
                         raw_data_hash, read_station, sql_daily)
from src.train import split_data

STATIONS = pd.DataFrame({"station_key": ["s1"], "station_name": ["Testabad"], "province": ["Punjab"]})


# ------------------------------------------------------------------ helpers / fixtures
def raw_rows(day: str, n_valid_ghi: int = 144, overrides: dict | None = None,
             with_rsi: bool = True) -> pd.DataFrame:
    """144 ten-minute raw rows (all strings, like the real files) for one day."""
    times = pd.date_range(day, periods=144, freq="10min").strftime("%Y-%m-%d %H:%M")
    df = pd.DataFrame({
        "time": times, "ghi_pyr": "500", "dni": "400", "dhi": "100", "air_temperature": "25",
        "relative_humidity": "50", "wind_speed": "2", "wind_speed_of_gust": "4",
        "wind_from_direction_st_dev": "10", "wind_from_direction": "180",
        "barometric_pressure": "990", "sensor_cleaning": "0", "comments": ""})
    if with_rsi:
        df["ghi_rsi"] = "500"
    df.loc[n_valid_ghi:, "ghi_pyr"] = "NaN"
    for (row, col), val in (overrides or {}).items():
        df.loc[row, col] = val
    return df


def to_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


@pytest.fixture(scope="session")
def features():
    if not config.FEATURES_DB.exists():
        pytest.fail("outputs/features.sqlite missing - run `python src/prepare.py` first")
    return load_features()


@pytest.fixture(scope="session")
def bundle():
    if not config.MODEL_PATH.exists():
        pytest.fail("outputs/model_bundle.joblib missing - run `python src/train.py` first")
    return joblib.load(config.MODEL_PATH)


@pytest.fixture(scope="session")
def splits(features):
    return split_data(features)


# ================================================================== A. unit tests
def test_schema_harmonisation_adds_missing_optional_column_as_empty_not_zero():
    recon = {"optional_column_absent": {}}
    df = read_station("s1", to_bytes(raw_rows("2016-01-01", with_rsi=False)), recon)
    assert "ghi_rsi" in df.columns and (df["ghi_rsi"] == "").all()
    assert recon["optional_column_absent"]["ghi_rsi"] == ["s1"]
    contract = apply_contract(df, {})
    assert contract["ghi_rsi"].isna().all()                 # missing column -> NaN, never 0


def test_missing_required_column_is_rejected():
    bad = raw_rows("2016-01-01").drop(columns=["barometric_pressure"])
    with pytest.raises(ValueError, match="missing columns"):
        read_station("s1", to_bytes(bad), {"optional_column_absent": {}})


def test_contract_handles_nan_code_impossible_values_and_modeled_data():
    raw = raw_rows("2016-01-01", n_valid_ghi=140, overrides={
        (0, "barometric_pressure"): "599.9",                                   # impossible
        (1, "comments"): "Tracking device not operational, DNI/DHI data modeled after Erbs",
        (2, "comments"): "Power supply failure"})
    raw.insert(0, "station_key", "s1")
    recon = {}
    out = apply_contract(raw, recon)
    assert recon["missing_code_values"]["ghi_pyr"] == 4                        # "NaN" text
    assert np.isnan(out.loc[0, "barometric_pressure"])
    assert recon["out_of_bounds_set_to_nan"]["barometric_pressure"] == 1
    assert np.isnan(out.loc[1, "dni"]) and np.isnan(out.loc[1, "dhi"])          # modeled -> NaN
    assert out.loc[2, "flag_power_failure"] == 1 and out.loc[3, "flag_power_failure"] == 0
    assert out.loc[3, "ghi_pyr"] == 500                                         # valid untouched
    night = raw_rows("2016-01-02", overrides={(0, "ghi_pyr"): "0"})
    night.insert(0, "station_key", "s1")
    assert apply_contract(night, {}).loc[0, "ghi_pyr"] == 0                     # real zero kept


def test_wrong_time_format_is_rejected():
    raw = raw_rows("2016-01-01")
    raw["time"] = "01/01/2016 10:00"
    raw.insert(0, "station_key", "s1")
    with pytest.raises(ValueError, match="timestamps"):
        apply_contract(raw, {})


def test_sql_daily_energy_needs_137_of_144_valid_readings():
    day1 = raw_rows("2016-01-01", n_valid_ghi=144)
    day2 = raw_rows("2016-01-02", n_valid_ghi=136)
    raw = pd.concat([day1, day2], ignore_index=True)
    raw.insert(0, "station_key", "s1")
    recon = {}
    readings = apply_contract(raw, recon)
    daily = sql_daily(readings, STATIONS, recon).set_index("date")
    assert len(daily) == 2 and recon["daily_rows_after_join"] == 2
    assert daily.loc["2016-01-01", "energy_kwh"] == pytest.approx(500 * 24 / 1000)   # 12 kWh/m2
    assert pd.isna(daily.loc["2016-01-02", "energy_kwh"])                            # incomplete
    assert daily.loc["2016-01-02", "valid_slots"] == 136
    assert daily.loc["2016-01-01", "station_name"] == "Testabad"                     # FK join


def test_lags_and_label_are_gap_aware():
    """2016-01-03 is missing: lag1 on 01-04 must be NaN, and the label of 01-02 must be NaN."""
    daily = pd.DataFrame({"station_key": "s1",
                          "date": ["2016-01-01", "2016-01-02", "2016-01-04"],
                          "energy_kwh": [5.0, 2.0, 6.0], "pressure_mean": 990.0,
                          "midday_mean": 600.0, "midday_sq": 360000.0})
    f = add_time_features(daily).set_index("date")
    assert f.loc["2016-01-02", "energy_lag1"] == 5.0
    assert np.isnan(f.loc["2016-01-04", "energy_lag1"])
    assert f.loc["2016-01-04", "energy_lag2"] == 2.0
    assert f.loc["2016-01-01", "poor_tomorrow"] == 1.0          # tomorrow 2.0 < 3.5
    assert np.isnan(f.loc["2016-01-02", "poor_tomorrow"])        # tomorrow missing -> NaN, not 0


# ================================================================== B. schema & contract
def test_required_columns_and_dtypes(features):
    for col in config.FEATURE_COLUMNS + ["station_key", "date", "target_date", "poor_tomorrow"]:
        assert col in features.columns, f"missing column {col}"
    for col in config.NUMERIC_FEATURES + ["poor_tomorrow"]:
        assert pd.api.types.is_numeric_dtype(features[col]), f"{col} is not numeric"
    assert pd.api.types.is_datetime64_any_dtype(features["date"])


def test_primary_key_unique_and_foreign_key_valid(features):
    assert not features.duplicated(["station_key", "date"]).any()
    reference = pd.read_csv(config.STATIONS_FILE)
    assert reference["station_key"].is_unique
    assert set(features["station_key"]) <= set(reference["station_key"])
    assert features["station_name"].notna().all() and features["province"].notna().all()


def test_values_within_physical_bounds(features):
    for col, (lo, hi) in config.FEATURE_BOUNDS.items():
        s = features[col].dropna()
        assert ((s >= lo) & (s <= hi)).all(), f"{col} outside [{lo}, {hi}]"


def test_no_silent_zero_fill(features):
    incomplete = features["valid_slots"] < config.MIN_VALID_SLOTS
    assert features.loc[incomplete, "energy_kwh"].isna().all()       # incomplete day -> NaN
    assert (features["energy_kwh"].dropna() > 0).all()              # a 0-energy day = zero-fill
    assert features.loc[features["energy_next"].isna(), "poor_tomorrow"].isna().all()
    assert (features["pressure_mean"].dropna() > 750).all()          # 599.9 hPa removed


def test_lag_and_label_match_calendar_neighbours(features):
    base = features[["station_key", "date", "energy_kwh"]]
    prev = base.assign(date=base["date"] + pd.Timedelta(days=1))
    m = features.merge(prev, on=["station_key", "date"], how="left", suffixes=("", "_prev"))
    np.testing.assert_allclose(m["energy_lag1"], m["energy_kwh_prev"], equal_nan=True)
    nxt = base.assign(date=base["date"] - pd.Timedelta(days=1))
    m2 = features.merge(nxt, on=["station_key", "date"], how="left", suffixes=("", "_next"))
    expected = np.where(m2["energy_kwh_next"].isna(), np.nan,
                        (m2["energy_kwh_next"] < config.POOR_DAY_KWH).astype(float))
    np.testing.assert_array_equal(m2["poor_tomorrow"].to_numpy(), expected)


def test_row_reconciliation_adds_up_and_raw_data_unchanged():
    r = json.loads(config.PREPARE_LOG.read_text(encoding="utf-8"))
    assert r["raw_rows"] == sum(r["raw_rows_per_station"].values())
    assert r["rows_after_contract"] == r["raw_rows"] - r["rows_dropped_bad_time"]
    assert r["rows_after_dedupe"] == r["rows_after_contract"] - r["duplicate_station_time_removed"]
    assert r["daily_rows_after_join"] == r["daily_rows_expected"] == r["feature_rows"]
    assert r["feature_rows"] == r["feature_rows_with_label"] + r["feature_rows_without_label"]
    assert all(r["contract_checks"].values())
    assert raw_data_hash(find_raw_files()) == r["raw_data_sha256"]   # raw files never edited


# ================================================================== C. split & leakage
def test_chronological_split_with_label_embargo(splits):
    tr, va, te = splits["train"], splits["val"], splits["test"]
    assert tr["date"].max() < va["date"].min() < te["date"].min()
    assert tr["target_date"].max() < va["date"].min()    # train labels never reach val
    assert va["target_date"].max() < te["date"].min()    # val labels never reach test


def test_split_dates_are_disjoint(splits):
    d = {k: set(v["date"]) for k, v in splits.items()}
    assert not (d["train"] & d["val"]) and not (d["train"] & d["test"]) and not (d["val"] & d["test"])


def test_preprocessing_fitted_on_train_only(bundle, splits):
    """Imputer medians inside the saved pipeline must equal TRAIN medians (not all-data medians)."""
    num = bundle["pipeline"].named_steps["prep"].named_transformers_["num"]
    train_medians = clean_input(splits["train"])[config.NUMERIC_FEATURES].median().to_numpy()
    np.testing.assert_allclose(num.named_steps["impute"].statistics_, train_medians)
    assert num.named_steps["scale"].n_samples_seen_ == len(splits["train"])
    all_medians = clean_input(pd.concat(splits.values()))[config.NUMERIC_FEATURES].median().to_numpy()
    assert not np.allclose(num.named_steps["impute"].statistics_, all_medians)


# ================================================================== D. smoke tests
def test_saved_model_scores_normal_missing_and_unseen_rows(bundle, splits):
    sample = splits["test"].head(3).copy()
    weird = sample.iloc[[0]].copy()
    weird[["energy_kwh", "rh_mean", "energy_lag1"]] = np.nan       # missing numerics
    weird["station_name"] = "Gwadar"                               # unseen category
    weird["province"] = "Unknown"
    batch = pd.concat([sample, weird], ignore_index=True)
    proba = bundle["pipeline"].predict_proba(batch)
    assert proba.shape == (4, 2)
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(score(bundle, batch)["decision"]).issubset({ALERT, NO_ALERT})


def test_dashboard_input_validation_flags_bad_values(bundle):
    row = pd.DataFrame([{"station_name": "Gwadar", "province": "Balochistan",
                         "energy_kwh": -3, "rh_mean": 140, "temp_mean": 20}])
    cleaned, warnings = validate_inputs(row, bundle["known_stations"])
    text = " ".join(warnings)
    assert np.isnan(cleaned.loc[0, "energy_kwh"]) and np.isnan(cleaned.loc[0, "rh_mean"])
    assert "energy_kwh" in text and "rh_mean" in text and "Gwadar" in text
    assert cleaned.loc[0, "temp_mean"] == 20


def test_logged_metrics_are_reproducible_from_saved_predictions(bundle):
    """Anti-fake-metric check: logged test metrics must be recomputable from the saved scores."""
    run = json.loads(config.EXPERIMENT_LOG.read_text(encoding="utf-8"))[-1]
    for key in ("timestamp_utc", "split_info", "models", "raw_data_sha256", "features_sha256"):
        assert key in run
    preds = pd.read_csv(config.PREDICTIONS_PATH)
    test = preds[preds["split"] == "test"]
    logged = run["models"]["hist_gradient_boosting"]["metrics"]["test"]
    recomputed = metrics_at_threshold(test["y_true"], test["score_model"], bundle["threshold"])
    for m in ("precision", "recall", "f1", "cost", "roc_auc"):
        assert recomputed[m] == pytest.approx(logged[m])
    assert run["models"]["hist_gradient_boosting"]["params"]["threshold"] == bundle["threshold"]
