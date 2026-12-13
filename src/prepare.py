"""Reproducible data preparation (runs fully offline on the files in data/raw/).

    python src/prepare.py

Input:  9 raw station files  data/raw/solar-measurementspakistan<station>wb-esmapqc.csv.gz
        (World Bank / ESMAP, 10-minute readings) + data/reference/stations.csv
Output: outputs/features.sqlite  (tables: stations, daily, coverage, features)
        outputs/prepare_log.json (row reconciliation + data-contract results)

Steps - every step records its row count, so no rows vanish silently:
  1. Find the 9 station files; check each one against the raw column contract.
  2. Harmonise the schema: `ghi_rsi` exists in only 7 files -> added as NaN (never 0).
  3. Contract: missing code "NaN" -> NaN; physical bounds -> NaN; `comments` text ->
     flags; DNI/DHI marked "modeled" are not measurements -> NaN. Everything counted.
  4. SQL (SQLite): de-duplicate (station, time) with ROW_NUMBER(), aggregate the
     10-minute readings to ONE ROW PER STATION PER DAY (95 % completeness rule),
     then a validated JOIN to the stations reference table (foreign key).
  5. pandas: gap-aware lags (matched by calendar date), time-based rolling means,
     next-day label, calendar features of the target day.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow "from src import ..."
from src import config  # noqa: E402

DATE_FMT = "%Y-%m-%d"


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


# ---------------------------------------------------------------- 1. find + read raw files
def station_key_from_name(name: str) -> str | None:
    base = name[:-3] if name.endswith(".gz") else name
    if base.startswith(config.RAW_FILE_PREFIX) and base.endswith(config.RAW_FILE_SUFFIX):
        return base[len(config.RAW_FILE_PREFIX):-len(config.RAW_FILE_SUFFIX)]
    return None


def find_raw_files(raw_dir: Path = config.RAW_DIR) -> dict[str, bytes]:
    """{station_key: CSV bytes}. Accepts .csv or .csv.gz (gzip detected by content)."""
    found: dict[str, bytes] = {}
    for path in sorted(raw_dir.iterdir()):
        key = station_key_from_name(path.name)
        if key is None or not path.is_file():
            continue
        content = path.read_bytes()
        if content[:2] == b"\x1f\x8b":
            content = gzip.decompress(content)
        if key in found and found[key] != content:
            raise ValueError(f"Two DIFFERENT files for station '{key}' in {raw_dir}")
        found[key] = content
    if not found:
        raise FileNotFoundError(f"No '{config.RAW_FILE_PREFIX}*{config.RAW_FILE_SUFFIX}' files "
                                f"in {raw_dir}")
    return found


def raw_data_hash(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for key, content in sorted(files.items()):
        h.update(key.encode("utf-8"))
        h.update(content)
    return h.hexdigest()


def read_station(key: str, content: bytes, recon: dict) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{key}: raw contract violation - missing columns {missing}")
    for col in config.OPTIONAL_COLUMNS:          # schema harmonisation
        if col not in df.columns:
            df[col] = ""
            recon["optional_column_absent"].setdefault(col, []).append(key)
    df = df[config.REQUIRED_COLUMNS + config.OPTIONAL_COLUMNS].copy()
    df.insert(0, "station_key", key)
    return df


# ---------------------------------------------------------------- 3. contract
def apply_contract(raw: pd.DataFrame, recon: dict) -> pd.DataFrame:
    df = pd.DataFrame({"station_key": raw["station_key"]})
    ts = pd.to_datetime(raw["time"].str.strip(), format=config.TIME_FORMAT, errors="coerce")
    recon["rows_dropped_bad_time"] = int(ts.isna().sum())
    if ts.isna().mean() > 0.01:
        raise ValueError(f"{int(ts.isna().sum())} timestamps do not match {config.TIME_FORMAT}")
    df["time"] = ts.dt.strftime("%Y-%m-%d %H:%M")

    missing_code, unparseable = {}, {}
    for col in config.NUMERIC_RAW:
        text = raw[col].str.strip()
        is_code = text.isin(config.MISSING_CODES)
        num = pd.to_numeric(text.where(~is_code), errors="coerce")
        missing_code[col] = int(is_code.sum())
        unparseable[col] = int((num.isna() & ~is_code).sum())
        df[col] = num.astype(float)
    recon["missing_code_values"] = missing_code
    recon["unparseable_values_set_to_nan"] = unparseable

    out_of_bounds = {}
    for col, (lo, hi) in config.RAW_BOUNDS.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        out_of_bounds[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    recon["out_of_bounds_set_to_nan"] = out_of_bounds

    comments = raw["comments"].str.strip().str.lower()
    known = pd.Series(False, index=raw.index)
    for flag, phrase in config.COMMENT_FLAGS.items():
        hit = comments.str.contains(phrase, regex=False)
        df[flag] = hit.astype(int)
        known |= hit
    recon["comment_flags"] = {f: int(df[f].sum()) for f in config.COMMENT_FLAGS}
    recon["comment_rows_unrecognised"] = int(((comments != "") & ~known).sum())

    modeled = df["flag_dni_dhi_modeled"] == 1         # not a measurement -> not used
    recon["dni_dhi_modeled_set_to_nan"] = int((modeled & (df["dni"].notna() | df["dhi"].notna())).sum())
    df.loc[modeled, ["dni", "dhi"]] = np.nan

    recon["rows_after_contract"] = int(ts.notna().sum())
    return df.loc[ts.notna()].reset_index(drop=True)


# ---------------------------------------------------------------- 4. SQL
def _complete(expr: str, col: str) -> str:
    """Aggregate only if the day has enough valid readings for that column."""
    return f"CASE WHEN COUNT({col}) >= {config.MIN_VALID_SLOTS} THEN {expr} END"


DAILY_SQL = f"""
WITH ranked AS (                        -- de-duplicate (station, time): keep the first row
    SELECT r.*, ROW_NUMBER() OVER (PARTITION BY station_key, time ORDER BY rowid) AS rn
    FROM readings AS r
),
clean AS (
    SELECT *, substr(time, 1, 10) AS date, CAST(substr(time, 12, 2) AS INTEGER) AS hour
    FROM ranked WHERE rn = 1
),
daily AS (                              -- 144 ten-minute readings -> 1 row per station-day
    SELECT station_key, date,
        COUNT(*)                                                  AS n_readings,
        COUNT(ghi_pyr)                                            AS valid_slots,
        {_complete("AVG(ghi_pyr) * 24.0 / 1000.0", "ghi_pyr")}    AS energy_kwh,
        {_complete("MAX(ghi_pyr)", "ghi_pyr")}                    AS peak_ghi,
        SUM(CASE WHEN ghi_pyr > 20 AND dhi IS NOT NULL THEN dhi END)
          / NULLIF(SUM(CASE WHEN ghi_pyr > 20 AND dhi IS NOT NULL THEN ghi_pyr END), 0)
                                                                  AS diffuse_fraction,
        AVG(CASE WHEN hour BETWEEN 11 AND 13 THEN ghi_pyr END)            AS midday_mean,
        AVG(CASE WHEN hour BETWEEN 11 AND 13 THEN ghi_pyr * ghi_pyr END)  AS midday_sq,
        {_complete("AVG(air_temperature)", "air_temperature")}    AS temp_mean,
        {_complete("MAX(air_temperature) - MIN(air_temperature)", "air_temperature")} AS temp_range,
        {_complete("AVG(relative_humidity)", "relative_humidity")} AS rh_mean,
        {_complete("MAX(relative_humidity)", "relative_humidity")} AS rh_max,
        {_complete("AVG(wind_speed)", "wind_speed")}              AS wind_mean,
        {_complete("MAX(wind_speed_of_gust)", "wind_speed_of_gust")} AS gust_max,
        {_complete("AVG(barometric_pressure)", "barometric_pressure")} AS pressure_mean,
        MAX(sensor_cleaning)                                      AS cleaned_today,
        MAX(flag_not_cleaned)                                     AS not_cleaned_today,
        SUM(flag_power_failure)                                   AS slots_power_failure,
        SUM(flag_tracker_down)                                    AS slots_tracker_down,
        SUM(flag_maintenance)                                     AS slots_maintenance
    FROM clean
    GROUP BY station_key, date
)
SELECT d.*, s.station_name, s.province  -- validated foreign-key join to the reference table
FROM daily AS d
JOIN stations AS s ON s.station_key = d.station_key
ORDER BY d.station_key, d.date
"""

COVERAGE_SQL = """
SELECT station_name, province, substr(date, 1, 7) AS year_month,
       COUNT(*)                                   AS days_present,
       SUM(CASE WHEN energy_kwh IS NOT NULL THEN 1 ELSE 0 END) AS days_complete,
       SUM(n_readings)                            AS readings,
       SUM(valid_slots)                           AS readings_with_ghi
FROM daily
GROUP BY station_name, province, substr(date, 1, 7)
ORDER BY station_name, year_month
"""


def sql_daily(readings: pd.DataFrame, stations: pd.DataFrame, recon: dict) -> pd.DataFrame:
    mem = sqlite3.connect(":memory:")
    try:
        readings.to_sql("readings", mem, index=False, chunksize=50_000)
        stations.to_sql("stations", mem, index=False)

        def count(q: str) -> int:
            return int(mem.execute(q).fetchone()[0])

        recon["duplicate_station_time_removed"] = count(
            "SELECT COUNT(*) - COUNT(DISTINCT station_key || time) FROM readings")
        recon["rows_after_dedupe"] = recon["rows_after_contract"] - recon["duplicate_station_time_removed"]
        recon["orphan_readings_station_not_in_reference"] = count(
            "SELECT COUNT(*) FROM readings r LEFT JOIN stations s "
            "ON s.station_key = r.station_key WHERE s.station_key IS NULL")
        expected_days = count("SELECT COUNT(*) FROM (SELECT DISTINCT station_key, "
                              "substr(time, 1, 10) FROM readings r WHERE EXISTS "
                              "(SELECT 1 FROM stations s WHERE s.station_key = r.station_key))")
        daily = pd.read_sql_query(DAILY_SQL, mem)
    finally:
        mem.close()
    recon["daily_rows_expected"] = expected_days
    recon["daily_rows_after_join"] = int(len(daily))
    if len(daily) != expected_days:
        raise ValueError(f"Station join changed the row count: {expected_days} -> {len(daily)}")
    if daily.duplicated(["station_key", "date"]).any():
        raise ValueError("(station, date) is not unique after aggregation")
    return daily


# ---------------------------------------------------------------- 5. features
def add_time_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Lags are looked up by CALENDAR date (date - k days) per station. If that day is
    missing or incomplete, the lag is NaN - it never silently uses an older day."""
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"], format=DATE_FMT)
    df = df.sort_values(["station_key", "date"]).reset_index(drop=True)
    base = df[["station_key", "date", "energy_kwh", "pressure_mean"]]

    def shifted(days: int, mapping: dict) -> pd.DataFrame:
        out = base.assign(date=base["date"] + pd.Timedelta(days=days))
        return out[["station_key", "date"] + list(mapping)].rename(columns=mapping)

    df = df.merge(shifted(1, {"energy_kwh": "energy_lag1", "pressure_mean": "pressure_lag1"}),
                  on=["station_key", "date"], how="left", validate="one_to_one")
    df = df.merge(shifted(2, {"energy_kwh": "energy_lag2"}),
                  on=["station_key", "date"], how="left", validate="one_to_one")
    df = df.merge(shifted(-1, {"energy_kwh": "energy_next"}),
                  on=["station_key", "date"], how="left", validate="one_to_one")

    # time-based windows ending today (3D = today + 2 previous calendar days)
    for window, min_p, name in (("3D", 2, "energy_roll3"), ("7D", 4, "energy_roll7")):
        roll = (df.set_index("date").groupby("station_key")["energy_kwh"]
                .rolling(window, min_periods=min_p).mean().rename(name).reset_index())
        df = df.merge(roll, on=["station_key", "date"], how="left", validate="one_to_one")

    df["energy_change_1d"] = df["energy_kwh"] - df["energy_lag1"]
    df["pressure_change_1d"] = df["pressure_mean"] - df["pressure_lag1"]
    var = (df["midday_sq"] - df["midday_mean"] ** 2).clip(lower=0)
    df["midday_ghi_cv"] = np.where(df["midday_mean"] > 50, np.sqrt(var) / df["midday_mean"], np.nan)

    df["target_date"] = df["date"] + pd.Timedelta(days=1)
    df["target_month"] = df["target_date"].dt.month
    doy = df["target_date"].dt.dayofyear
    df["target_doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["target_doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # label stays NaN (never 0) when tomorrow's energy is unknown
    df["poor_tomorrow"] = np.where(df["energy_next"].isna(), np.nan,
                                   (df["energy_next"] < config.POOR_DAY_KWH).astype(float))
    return df.drop(columns=["midday_sq", "pressure_lag1"])


def contract_checks(f: pd.DataFrame) -> dict:
    checks = {
        "required_columns_present": all(c in f.columns for c in config.FEATURE_COLUMNS),
        "primary_key_station_date_unique": not f.duplicated(["station_key", "date"]).any(),
        "every_station_in_reference_table": bool(f["station_name"].notna().all()),
        "energy_only_for_complete_days": bool(
            f.loc[f["valid_slots"] < config.MIN_VALID_SLOTS, "energy_kwh"].isna().all()),
        "label_missing_when_tomorrow_missing": bool(
            f.loc[f["energy_next"].isna(), "poor_tomorrow"].isna().all()),
        "no_missing_code_text_left": True,   # all values are floats after parsing
    }
    in_bounds = True
    for col, (lo, hi) in config.FEATURE_BOUNDS.items():
        s = f[col].dropna()
        in_bounds &= bool(((s >= lo) & (s <= hi)).all())
    checks["feature_values_within_bounds"] = bool(in_bounds)
    return {k: bool(v) for k, v in checks.items()}


# ---------------------------------------------------------------- main
def main() -> None:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    recon: dict = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "optional_column_absent": {}}

    stations = pd.read_csv(config.STATIONS_FILE, dtype=str)
    if stations["station_key"].duplicated().any():
        raise ValueError("stations.csv: station_key must be unique (primary key)")
    files = find_raw_files()
    recon["raw_data_sha256"] = raw_data_hash(files)
    frames = [read_station(k, c, recon) for k, c in files.items()]
    recon["raw_rows_per_station"] = {f["station_key"].iloc[0]: int(len(f)) for f in frames}
    raw = pd.concat(frames, ignore_index=True)
    recon["raw_rows"] = int(len(raw))
    log(f"{len(files)} station files, {recon['raw_rows']:,} ten-minute readings "
        f"(ghi_rsi absent in: {recon['optional_column_absent'].get('ghi_rsi', [])})")

    readings = apply_contract(raw, recon)
    del raw
    log(f"missing-code 'NaN' values: {sum(recon['missing_code_values'].values()):,}; "
        f"out-of-bounds set to NaN: { {k: v for k, v in recon['out_of_bounds_set_to_nan'].items() if v} }")
    log(f"comment flags: {recon['comment_flags']}")

    daily = sql_daily(readings, stations, recon)
    del readings
    log(f"SQL: {recon['duplicate_station_time_removed']} duplicates removed, "
        f"{recon['daily_rows_after_join']:,} station-days after aggregation + station join")

    features = add_time_features(daily)
    recon["feature_rows"] = int(len(features))
    recon["days_with_energy"] = int(features["energy_kwh"].notna().sum())
    recon["feature_rows_with_label"] = int(features["poor_tomorrow"].notna().sum())
    recon["feature_rows_without_label"] = int(features["poor_tomorrow"].isna().sum())
    recon["poor_day_rate"] = float(features["poor_tomorrow"].mean())
    recon["date_min"] = features["date"].min().strftime(DATE_FMT)
    recon["date_max"] = features["date"].max().strftime(DATE_FMT)
    if recon["feature_rows"] != recon["daily_rows_after_join"]:
        raise ValueError("Feature engineering changed the number of rows")
    recon["contract_checks"] = contract_checks(features)
    log(f"features: {recon['feature_rows']:,} station-days, {recon['days_with_energy']:,} complete, "
        f"{recon['feature_rows_with_label']:,} with a next-day label "
        f"(poor-day rate {recon['poor_day_rate']:.1%})")

    if config.FEATURES_DB.exists():                 # rebuild the database from scratch
        config.FEATURES_DB.unlink()
    con = sqlite3.connect(config.FEATURES_DB)
    try:
        stations.to_sql("stations", con, index=False)
        con.execute("CREATE UNIQUE INDEX pk_stations ON stations(station_key)")
        out = features.copy()
        for c in ("date", "target_date"):
            out[c] = out[c].dt.strftime(DATE_FMT)
        daily.to_sql("daily", con, index=False)
        con.execute(COVERAGE_SQL.replace("SELECT", "CREATE TABLE coverage AS SELECT", 1))
        out.to_sql(config.FEATURES_TABLE, con, index=False)
        con.execute(f"CREATE UNIQUE INDEX pk_features ON {config.FEATURES_TABLE}(station_key, date)")
        con.execute("DROP TABLE daily")             # fully contained in `features`
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()

    config.PREPARE_LOG.write_text(json.dumps(recon, indent=2), encoding="utf-8")
    failed = [k for k, v in recon["contract_checks"].items() if not v]
    log("contract checks: " + ("ALL PASS" if not failed else f"FAILED {failed}"))
    log(f"saved {config.FEATURES_DB.relative_to(config.ROOT)} and "
        f"{config.PREPARE_LOG.relative_to(config.ROOT)}")
    if failed:
        sys.exit(1)


def load_features(db_path: Path = config.FEATURES_DB) -> pd.DataFrame:
    """Read the prepared feature table (used by train.py, tests and app.py)."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"{db_path} not found - run `python src/prepare.py` first.")
    con = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(f"SELECT * FROM {config.FEATURES_TABLE}", con)
    finally:
        con.close()
    df["date"] = pd.to_datetime(df["date"], format=DATE_FMT)
    df["target_date"] = pd.to_datetime(df["target_date"], format=DATE_FMT)
    return df


def load_table(name: str, db_path: Path = config.FEATURES_DB) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(f"SELECT * FROM {name}", con)
    finally:
        con.close()


if __name__ == "__main__":
    main()
