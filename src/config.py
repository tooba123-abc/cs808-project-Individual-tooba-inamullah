"""Central configuration: paths, seeds, data-contract constants and feature lists.

Every other file imports from here, so there are NO hardcoded absolute paths
anywhere in the project. All paths are built relative to the repository root.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]               # repository root
RAW_DIR = ROOT / "data" / "raw"                          # 9 raw station files (gzip, never edited)
STATIONS_FILE = ROOT / "data" / "reference" / "stations.csv"   # station -> province lookup
OUT_DIR = ROOT / "outputs"                               # everything generated

FEATURES_DB = OUT_DIR / "features.sqlite"                # analysis-ready database (SQLite)
FEATURES_TABLE = "features"                              # one row per station per day
PREPARE_LOG = OUT_DIR / "prepare_log.json"               # row reconciliation + contract results
MODEL_PATH = OUT_DIR / "model_bundle.joblib"             # fitted pipeline + metadata
EXPERIMENT_LOG = OUT_DIR / "experiment_log.json"         # one entry appended per training run
PREDICTIONS_PATH = OUT_DIR / "predictions.csv"           # val/test scores used by the dashboard
IMPORTANCE_PATH = OUT_DIR / "feature_importance.csv"     # permutation importance (validation)

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- raw data contract
# Raw files: World Bank / ESMAP "Pakistan - Solar Radiation Measurement Data", QC CSVs,
# one file per station, named solar-measurementspakistan<station>wb-esmapqc.csv(.gz)
RAW_FILE_PREFIX = "solar-measurementspakistan"
RAW_FILE_SUFFIX = "wb-esmapqc.csv"
TIME_FORMAT = "%Y-%m-%d %H:%M"                           # e.g. 2014-10-17 11:20 (local time)
SLOT_MINUTES = 10                                        # one reading every 10 minutes
SLOTS_PER_DAY = 144
REQUIRED_COLUMNS = [
    "time", "ghi_pyr", "dni", "dhi", "air_temperature", "relative_humidity",
    "wind_speed", "wind_speed_of_gust", "wind_from_direction_st_dev",
    "wind_from_direction", "barometric_pressure", "sensor_cleaning", "comments",
]
OPTIONAL_COLUMNS = ["ghi_rsi"]                           # only in 7 of the 9 files
NUMERIC_RAW = [c for c in REQUIRED_COLUMNS + OPTIONAL_COLUMNS if c not in ("time", "comments")]
MISSING_CODES = ["NaN", ""]                              # how the source writes "no value"

# Physical bounds for 10-minute readings (inclusive). Outside -> NaN, counted.
RAW_BOUNDS = {
    "ghi_pyr": (0, 1500), "ghi_rsi": (0, 1500), "dni": (0, 1400), "dhi": (0, 1000),  # W/m2
    "air_temperature": (-30, 55),                         # deg C
    "relative_humidity": (0, 100),                        # %
    "wind_speed": (0, 60), "wind_speed_of_gust": (0, 80),  # m/s
    "wind_from_direction": (0, 360), "wind_from_direction_st_dev": (0, 180),  # degrees
    "barometric_pressure": (750, 1100),                   # hPa (Quetta ~840 is valid, 599.9 is not)
    "sensor_cleaning": (0, 1),                            # 0/1 flag
}

# Known `comments` texts -> boolean flags (anything else is counted as "other")
COMMENT_FLAGS = {
    "flag_power_failure": "power supply failure",
    "flag_tracker_down": "tracking device not operational",
    "flag_maintenance": "station maintenance",
    "flag_not_cleaned": "sensors not cleaned",
    "flag_dni_dhi_modeled": "modeled after",
}

# A day's energy is only computed if >= 95 % of its 144 readings have a valid GHI
MIN_VALID_SLOTS = 137

# ---------------------------------------------------------------- prediction task
# Target: will TOMORROW be a "poor solar day" at this station, i.e. daily
# global horizontal irradiation < 3.5 kWh/m2 (clouds, smog, dust, monsoon)?
POOR_DAY_KWH = 3.5

# Chronological split on the observation date. The label date (date + 1) must also
# stay inside the same window (1-day embargo, enforced in train.py).
# Chosen so every split contains winter (fog/smog) days: a summer-only validation set
# (May-Oct 2016) had just 4 % poor days and would tune the threshold for the wrong season.
TRAIN_END = "2015-12-31"                                 # 2014-10-17 .. 2015-12-31
VAL_START, VAL_END = "2016-01-01", "2016-08-31"          # winter + spring + monsoon
TEST_START = "2016-09-01"                                # 2016-09-01 .. 2017-04-30

COST_FN = 3.0      # missed poor day (people relied on solar and had no backup ready)
COST_FP = 1.0      # false alarm (backup prepared for nothing)

# ---------------------------------------------------------------- features
NUMERIC_FEATURES = [
    "energy_kwh", "energy_lag1", "energy_lag2", "energy_roll3", "energy_roll7",
    "energy_change_1d", "peak_ghi", "diffuse_fraction", "midday_ghi_cv",
    "temp_mean", "temp_range", "rh_mean", "rh_max", "wind_mean", "gust_max",
    "pressure_mean", "pressure_change_1d", "valid_slots",
    "cleaned_today", "not_cleaned_today",
    "target_month", "target_doy_sin", "target_doy_cos",
]
CATEGORICAL_FEATURES = ["station_name", "province"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_BOUNDS = {
    "energy_kwh": (0, 12), "energy_lag1": (0, 12), "energy_lag2": (0, 12),
    "energy_roll3": (0, 12), "energy_roll7": (0, 12), "energy_change_1d": (-12, 12),
    "peak_ghi": (0, 1500), "diffuse_fraction": (0, 1.5), "midday_ghi_cv": (0, 5),
    "temp_mean": (-30, 55), "temp_range": (0, 50), "rh_mean": (0, 100), "rh_max": (0, 100),
    "wind_mean": (0, 60), "gust_max": (0, 80), "pressure_mean": (750, 1100),
    "pressure_change_1d": (-100, 100), "valid_slots": (0, 144),
    "cleaned_today": (0, 1), "not_cleaned_today": (0, 1),
    "target_month": (1, 12), "target_doy_sin": (-1, 1), "target_doy_cos": (-1, 1),
}
