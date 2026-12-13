# CS-808 Project: Pakistan Next-Day Poor Solar Day Alert

An end-to-end, locally reproducible data product built on **real measurements from 9 World Bank / ESMAP solar stations in Pakistan** (10-minute readings, 2014–2017). It predicts whether **tomorrow** will be a **poor solar day** (daily solar energy < 3.5 kWh/m²) at a station, so solar users and planners can prepare backup a day ahead.

- **Pipeline:** raw station files → data contract → SQL aggregation + join (SQLite) → leakage-safe scikit-learn pipeline → pytest suite → 4-view Streamlit dashboard
- **Documents:** `DATA_CONTRACT.md` (grain, keys, types, ranges, missing values) and `SYSTEM_CARD.md` (intended use, results, failure modes, drift, refused use)
- **Walkthrough:** `notebooks/project_walkthrough.ipynb` shows every step with its results

## Quickstart (3 commands, run from the repository root)
```bash
pip install -r requirements.txt
python src/prepare.py && python src/train.py && pytest
streamlit run app.py
```
The dashboard opens at http://localhost:8501. The raw data is already in `data/raw/`, so **no internet is needed** after `pip install`, and there are **no hardcoded paths**. A full run takes about 30 seconds on a laptop (CPU only).

*Windows PowerShell 5 does not accept `&&`. Run the three commands of line 2 one at a time:*
```
python src/prepare.py
python src/train.py
pytest
```

Recommended: Python 3.10–3.13 in a clean virtual environment:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Optional: to open the walkthrough notebook, `pip install notebook`, then run `jupyter notebook notebooks/project_walkthrough.ipynb`.

## What each step does
| Step | File | What it does | Outputs |
|---|---|---|---|
| Prepare | `src/prepare.py` | Reads the 9 raw files; harmonises their schema (`ghi_rsi` missing in 2 files → NaN, never 0); data contract ("NaN" code, physical bounds, comment flags, modeled values removed); **SQL**: de-duplicate with `ROW_NUMBER()`, aggregate 144 ten-minute readings → 1 row per station-day (≥ 137 valid readings), validated join to `stations`; gap-aware lags, rolling means, next-day label | `outputs/features.sqlite`, `outputs/prepare_log.json` (row reconciliation) |
| Train | `src/train.py` | Chronological split (train 2014-10 to 2015-12, val 2016-01 to 2016-08, test 2016-09 to 2017-04) with a 1-day embargo; persistence rule and logistic regression baselines vs HistGradientBoosting, with identical preprocessing fitted on train only; hyper-parameters and threshold tuned on validation; test scored once | `outputs/model_bundle.joblib`, `outputs/predictions.csv`, `outputs/experiment_log.json`, `outputs/feature_importance.csv` (permutation importance on validation) |
| Test | `tests/test_pipeline.py` | **18 tests:** schema harmonisation, contract (NaN code, impossible and modeled values, real zeros kept), SQL 95 % completeness rule, gap-aware lags, PK/FK, bounds, no zero-fill, row reconciliation + raw-data hash, chronological split + embargo, train-only preprocessing, model smoke test with missing/unseen inputs, input validation, logged metrics recomputable | pass/fail |
| Dashboard | `app.py` (+ `.streamlit/config.toml` theme) | Solar-themed, interactive **Plotly** charts (hover, zoom), sidebar with project facts, results strip (4 KPI cards) above **exactly 4 tabs**. **View 1** Data Health & Provenance · **View 2** Interactive EDA (province/station/season/date filters) · **View 3** Model & Decision Lab (baseline vs model, threshold slider, confusion matrix, subgroup audit; a collapsed “More results” section holds ROC/PR curves, feature importance, prediction timeline, calibration and month-by-month results) · **View 4** Live Scoring & Predictions (pick a day → location chart (longitude × latitude) with every station's prediction vs what really happened; live form or CSV scoring with input validation and a gauge; saved model only) | web app |

## Results (held-out test set: Sep 2016 – Apr 2017, 2,139 station-days)
| Model | Precision | Recall | F1 | ROC-AUC | Cost (3·FN + FP) |
|---|---|---|---|---|---|
| Persistence rule | 0.776 | 0.775 | 0.776 | 0.856 | 419 |
| Logistic regression | 0.640 | 0.865 | 0.735 | 0.935 | 416 |
| **HistGradientBoosting** | **0.729** | **0.839** | **0.780** | **0.946** | **370** |

Weakest subgroups: the sunny stations (Hyderabad, Khuzdar, Quetta, Karachi; recall 0.33–0.42) and spring/monsoon days. See `SYSTEM_CARD.md`.

## Repository tree
```
.
├── README.md                 # this file
├── SYSTEM_CARD.md            # 1-page model / system card
├── DATA_CONTRACT.md          # grain, keys, types, ranges, missingness policy
├── requirements.txt
├── pytest.ini                # lets `pytest` run from the repo root
├── app.py                    # 4-view Streamlit dashboard
├── .streamlit/config.toml    # dashboard colour theme
├── data/
│   ├── raw/                  # 9 raw World Bank station files (.csv.gz, never edited)
│   └── reference/stations.csv  # station -> province + approximate city coordinates for the map
├── src/
│   ├── config.py             # paths, seed, contract bounds, split dates, features
│   ├── prepare.py            # contract + SQL aggregation/join + gap-aware features
│   ├── modeling.py           # shared preprocessing + model pipelines + persistence rule
│   ├── evaluation.py         # metric helpers shared by train, tests and dashboard
│   ├── train.py              # leakage-safe training, tuning, logging
│   └── dashboard_utils.py    # input validation + scoring for view 4
├── tests/test_pipeline.py    # pytest suite (18 tests)
├── notebooks/project_walkthrough.ipynb   # step-by-step walkthrough with results
└── outputs/                  # generated by prepare/train (rebuilt from scratch on every run)
```

## Team member contributions
| Member | Student ID | Contributions |
|---|---|---|
| Tooba Inamullah | 80129 | Individual submission (solo work approved by the instructor): dataset selection and data contract, data preparation and SQL, modelling and evaluation, test suite, dashboard, documentation, notebook |

## AI assistance (course policy disclosure)
Claude (Anthropic) was used to help choose and inspect the dataset and to write the pipeline code, tests, dashboard, notebook and first drafts of the documentation. I ran every step on the real data, checked the outputs, and can explain every file, SQL query, test and design decision.

## Data credit
Data obtained from the World Bank via ENERGYDATA.info, under a project funded by the Energy Sector Management Assistance Program (ESMAP). *Pakistan - Solar Radiation Measurement Data*, 2017. Licence: CC BY 4.0.
