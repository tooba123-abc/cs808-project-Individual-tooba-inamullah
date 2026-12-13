# System / Model Card: Pakistan Next-Day Poor Solar Day Alert

**Model:** scikit-learn `HistGradientBoostingClassifier` (learning rate 0.05, depth 3, 300 trees) in a `Pipeline` with median imputation plus missing flags, scaling, and one-hot station/province (unknown categories ignored). Alert threshold 0.33. Artifact: `outputs/model_bundle.joblib`; runs are logged in `outputs/experiment_log.json`.

## Intended use and users
Predicts whether **tomorrow's** solar energy at one of 9 Pakistani stations will be **< 3.5 kWh/m²** (a poor solar day). It's meant for solar-home owners, installers and energy planners who want a day-ahead warning to arrange backup or plan maintenance. Input: today's daily station summary, the station, and tomorrow's date.

## Data coverage and known biases
- World Bank / ESMAP measurements, **Oct 2014 – Apr 2017**: 7,113 station-days (6,993 complete), 20.8 % of them poor.
- **Unequal history:** Khuzdar and Quetta start in Sep 2015, and Hyderabad, Karachi and Peshawar in Apr 2015.
- **Unequal base rates:** poor days are common in Islamabad (37 %), Lahore (33 %) and Peshawar (32 %), but rare in Hyderabad (3 %) and Khuzdar (4 %).
- The data is from before 2018 and comes from one sensor per city, so it may not match today's smog and climate.

## Validation protocol
Chronological split with a 1-day label embargo: **train** 2014-10 → 2015-12, **validation** 2016-01 → 2016-08, **test** 2016-09 → 2017-04. Every split contains winter fog/smog days. Preprocessing is fitted on train only. Hyper-parameters and the threshold (lowest cost, missed day = 3 × false alarm) are chosen on validation. Test is scored once.

| Test (2,139 days, 466 poor) | Precision | Recall | F1 | ROC-AUC | Cost |
|---|---|---|---|---|---|
| Persistence rule | 0.776 | 0.775 | 0.776 | 0.856 | 419 |
| Logistic regression | 0.640 | 0.865 | 0.735 | 0.935 | 416 |
| **Gradient boosting** | **0.729** | **0.839** | **0.780** | **0.946** | **370** |

The strongest inputs (permutation importance on validation) are today's energy, the season, peak sunlight and the 7-day mean. Calibration: high and low scores are honest (said 96 % → 93 % were poor), but mid-range scores are over-confident (said 45 % → 32 %).

## Subgroup failure modes (test, threshold 0.33)
- **Sunny stations:** recall 0.89–0.93 in Islamabad, Lahore, Multan and Peshawar, but **0.33 in Hyderabad, 0.36 in Khuzdar, 0.39 in Quetta (precision 0.31) and 0.42 in Karachi**. Poor days there are rare and sudden.
- **Province:** Balochistan 0.38 and Sindh 0.39, against Punjab 0.89.
- **Season:** winter 0.86 but spring 0.35. All 4 monsoon poor days in the test set were missed.
- **After data gaps:** lags are imputed, so scores are less reliable.

## Drift and monitoring triggers
Re-validate or retrain when any of these happens:
1. More than 5 % of a station's days in a month are incomplete, or a data-contract check fails.
2. A station's monthly mean energy, humidity or diffuse fraction is more than 2 SD from the same month in training.
3. Rolling 30-day recall falls below 0.70 or precision below 0.55 in any province.
4. The poor-day rate in a season moves more than 10 points from training.
5. A new station, a sensor replacement or recalibration, or a gap longer than 7 days.

## Ethical risks
Users may over-trust a "no alert" in Sindh or Balochistan, where the model is weakest, so the benefit is unequal across regions. The stale 2014–17 data could mislead planners if it is used without re-validation.

## Out of scope: refused use
**Refused:** automatic load-shedding or disconnection of consumers, setting tariffs or net-metering payments, or approving solar financing from this model. These decisions affect people's power and money, and the model has known regional blind spots. It is also not valid for hourly forecasts, a specific panel's output, other locations, or replacing Pakistan Meteorological Department warnings.
