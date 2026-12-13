# Data Contract

## Source, licence, provenance
| Item | Value |
|---|---|
| Dataset | *Pakistan - Solar Radiation Measurement Data*, World Bank / ESMAP, energydata.info (quality-controlled "QC" CSV files) |
| Citation | "Data obtained from the World Bank via ENERGYDATA.info, under a project funded by the Energy Sector Management Assistance Program (ESMAP). Pakistan - Solar Radiation Measurement Data, 2017." |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0): use and redistribution allowed with credit |
| What it measures | 10-minute averages from 9 automated solar stations: solar irradiance (GHI, DNI, DHI), air temperature, humidity, wind, pressure, sensor cleaning, operator comments |
| Stations / period | Bahawalpur, Hyderabad, Islamabad, Karachi, Khuzdar, Lahore, Multan, Peshawar, Quetta; 2014-10-17 to 2017-05-01 (start date differs per station) |
| Raw files in repo | `data/raw/solar-measurementspakistan<station>wb-esmapqc.csv.gz`: the downloaded CSVs, byte-for-byte, gzip-compressed (69 MB → 18 MB). Never edited. |
| Reference table | `data/reference/stations.csv`: station_key → station name, province and **approximate city-centre coordinates** used only to place stations on the dashboard map (written by the project team; not exact sensor locations) |
| Integrity | SHA-256 of the raw files is stored in `outputs/prepare_log.json` and in every training run in `outputs/experiment_log.json`; a test checks it still matches |

## Grain and keys
| Table | Grain (one row =) | Primary key | Foreign key |
|---|---|---|---|
| raw station file | one 10-minute reading at one station | (`station_key`, `time`) | `station_key` (from the file name) → `stations` |
| `stations` (`outputs/features.sqlite`) | one station | `station_key` | - |
| `coverage` | one station × one month | (`station_name`, `year_month`) | - |
| **`features`** (modelling table) | **one station × one calendar day** | **(`station_key`, `date`)**, enforced by a unique index | `station_key` → `stations.station_key` |

Join validation in `src/prepare.py` stops the run if (a) the station join changes the number of station-days, or (b) (`station_key`, `date`) is not unique. Readings whose station is missing from the reference table are counted (0 in this data).

## Raw columns, types, valid ranges
| Column | Type | Unit | Valid range | If invalid |
|---|---|---|---|---|
| `time` | timestamp `YYYY-MM-DD HH:MM` (local time) | - | exact format, 10-minute steps | row dropped and counted; run stops if > 1 % |
| `ghi_pyr` | float | W/m² | 0 – 1500 | NaN, counted |
| `ghi_rsi` | float | W/m² | 0 – 1500 | NaN; **absent in 2 files (Bahawalpur, Islamabad) → added as NaN, never 0** |
| `dni`, `dhi` | float | W/m² | 0 – 1400 / 0 – 1000 | NaN; also NaN when the comment says the values were *modeled* (303 rows) |
| `air_temperature` | float | °C | −30 – 55 | NaN |
| `relative_humidity` | float | % | 0 – 100 | NaN |
| `wind_speed`, `wind_speed_of_gust` | float | m/s | 0 – 60 / 0 – 80 | NaN |
| `wind_from_direction`, `..._st_dev` | float | degrees | 0 – 360 / 0 – 180 | NaN |
| `barometric_pressure` | float | hPa | 750 – 1100 (Quetta ≈ 840 is valid) | NaN (13 Lahore readings of 599.9) |
| `sensor_cleaning` | 0/1 | - | {0, 1} | NaN |
| `comments` | free text | - | any | mapped to 5 flags (below) |

## Missing-value policy
- **Missing code:** the source writes missing values as the text `NaN` (462,321 values in total). They are parsed as NaN and counted per column.
- **Never zero-filled.** A missing column, a missing reading or an invalid value stays NaN. A real 0 (night-time irradiance, calm wind) is kept as 0.
- **Comments → flags:** "Power supply failure" (12,274 readings), "Tracking device not operational" (28,522), "Station maintenance" (544), "Sensors not cleaned" (13,818), "...data modeled after Erbs..." (303). Unrecognised comments are counted (0).
- **Daily completeness:** a day's energy and daily weather values are computed only if **≥ 137 of 144** readings are valid (95 %). Otherwise they stay NaN: 120 of 7,113 station-days.
- **Gaps:** lags (`energy_lag1`, `energy_lag2`, `pressure_change_1d`) are looked up by **calendar date**, so a missing or incomplete day makes the next day's lag NaN instead of reusing an older day. Rolling means use time-based windows (3 or 7 calendar days, minimum 2 or 4 valid days).
- **Label:** `poor_tomorrow` = 1 if tomorrow's energy < 3.5 kWh/m², 0 if ≥ 3.5, and **NaN if tomorrow is missing or incomplete**. Rows without a label stay in the table but are not used for training or evaluation.
- **In the model:** remaining NaNs are filled with **training-set medians** inside the scikit-learn pipeline, which also adds a missing-indicator column.

## Feature table (`features`), modelling columns
| Feature | Meaning | Valid range |
|---|---|---|
| `energy_kwh` | today's solar energy = mean GHI × 24 h / 1000 | 0 – 12 kWh/m² |
| `energy_lag1`, `energy_lag2`, `energy_roll3`, `energy_roll7`, `energy_change_1d` | yesterday, 2 days ago, 3- and 7-day means, change since yesterday | 0 – 12 (change −12 – 12) |
| `peak_ghi`, `diffuse_fraction`, `midday_ghi_cv` | max GHI, share of diffuse light (haze/cloud), variability 11:00-13:59 (passing clouds) | 0 – 1500, 0 – 1.5, 0 – 5 |
| `temp_mean`, `temp_range`, `rh_mean`, `rh_max`, `wind_mean`, `gust_max`, `pressure_mean`, `pressure_change_1d` | today's weather | see bounds in `src/config.py` |
| `valid_slots`, `cleaned_today`, `not_cleaned_today` | data quality and sensor-cleaning flags | 0 – 144, 0/1, 0/1 |
| `target_month`, `target_doy_sin`, `target_doy_cos` | calendar of **tomorrow** (known in advance, so not leakage) | 1 – 12, −1 – 1 |
| `station_name`, `province` | categories (one-hot encoded; unseen values ignored) | 9 stations / 5 provinces |

Every rule above is checked automatically by `pytest` (`tests/test_pipeline.py`) and shown as PASS/FAIL in dashboard view 1.
