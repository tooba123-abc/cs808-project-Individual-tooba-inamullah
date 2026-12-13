"""Leakage-safe training.

    python src/train.py

1. Load the `features` table from outputs/features.sqlite; keep rows that have a label.
2. Chronological split with a 1-day embargo: a row's label is TOMORROW, so the label
   date (target_date) must also stay inside the same split window.
3. Three models on identical splits; the two learned models share identical preprocessing:
     - persistence rule      (naive baseline: tomorrow = today)
     - logistic regression   (simple learned baseline)
     - HistGradientBoosting  (stronger model, small grid tuned on VALIDATION only)
4. Alert threshold chosen on VALIDATION only (lowest cost: missed poor day = 3, false alarm = 1).
5. Frozen models are scored ONCE on the held-out TEST split.
6. Save outputs/model_bundle.joblib, outputs/predictions.csv, and append the run to
   outputs/experiment_log.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.evaluation import best_cost_threshold, metrics_at_threshold  # noqa: E402
from src.modeling import (HGB_GRID, gradient_boosting, logistic_baseline,  # noqa: E402
                          persistence_scores)
from src.prepare import load_features  # noqa: E402

D = "%Y-%m-%d"


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def split_data(features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chronological split on `date`; each label date stays inside its own window."""
    df = features[features["poor_tomorrow"].notna()].copy()
    train_end = pd.Timestamp(config.TRAIN_END)
    val_start, val_end = pd.Timestamp(config.VAL_START), pd.Timestamp(config.VAL_END)
    test_start = pd.Timestamp(config.TEST_START)
    splits = {
        "train": df[df["target_date"] <= train_end],
        "val": df[(df["date"] >= val_start) & (df["target_date"] <= val_end)],
        "test": df[df["date"] >= test_start],
    }
    for name, part in splits.items():
        if part.empty:
            raise ValueError(f"'{name}' split is empty - check split dates in config.py")
        if part["poor_tomorrow"].nunique() < 2:
            raise ValueError(f"'{name}' split contains only one class")
    return {k: v.sort_values(["date", "station_key"]).reset_index(drop=True)
            for k, v in splits.items()}


def features_hash(df: pd.DataFrame) -> str:
    cols = ["station_key", "date"] + config.FEATURE_COLUMNS + ["poor_tomorrow"]
    data = df[cols].sort_values(["station_key", "date"]).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    features = load_features()
    X = split_data(features)
    y = {k: v["poor_tomorrow"].astype(int).to_numpy() for k, v in X.items()}
    split_info = {
        k: {"start": v["date"].min().strftime(D), "end": v["date"].max().strftime(D),
            "last_label_date": v["target_date"].max().strftime(D),
            "rows": int(len(v)), "poor_day_rate": float(y[k].mean())}
        for k, v in X.items()
    }
    for k, info in split_info.items():
        log(f"{k:5s}: {info['start']} .. {info['end']}  rows={info['rows']:,}  "
            f"poor-day rate={info['poor_day_rate']:.3f}")

    # ---- 1) naive persistence baseline (nothing to fit)
    persist_val = persistence_scores(X["val"])
    # ---- 2) logistic regression baseline (fitted on TRAIN only)
    logreg = logistic_baseline().fit(X["train"], y["train"])
    logreg_val = logreg.predict_proba(X["val"])[:, 1]

    # ---- 3) gradient boosting, hyper-parameters picked by VALIDATION PR-AUC
    tuning, best, best_params, best_score = [], None, None, -np.inf
    for params in HGB_GRID:
        model = gradient_boosting(**params).fit(X["train"], y["train"])
        val_score = metrics_at_threshold(y["val"], model.predict_proba(X["val"])[:, 1], 0.5)["pr_auc"]
        tuning.append({"params": params, "val_pr_auc": val_score})
        log(f"HGB {params} -> val PR-AUC {val_score:.4f}")
        if val_score > best_score:
            best, best_params, best_score = model, params, val_score
    hgb_val = best.predict_proba(X["val"])[:, 1]

    # ---- 4) alert thresholds from VALIDATION only
    thr_hgb = best_cost_threshold(y["val"], hgb_val)
    thr_logreg = best_cost_threshold(y["val"], logreg_val)
    log(f"validation-chosen thresholds: HGB={thr_hgb:.2f}, logistic={thr_logreg:.2f}")

    # ---- 5) frozen models scored ONCE on test
    persist_test = persistence_scores(X["test"])
    logreg_test = logreg.predict_proba(X["test"])[:, 1]
    hgb_test = best.predict_proba(X["test"])[:, 1]

    results = {
        "persistence_rule": {
            "val": metrics_at_threshold(y["val"], persist_val, 0.5),
            "test": metrics_at_threshold(y["test"], persist_test, 0.5)},
        "logistic_regression": {
            "val": metrics_at_threshold(y["val"], logreg_val, thr_logreg),
            "test": metrics_at_threshold(y["test"], logreg_test, thr_logreg)},
        "hist_gradient_boosting": {
            "val": metrics_at_threshold(y["val"], hgb_val, thr_hgb),
            "test": metrics_at_threshold(y["test"], hgb_test, thr_hgb)},
    }
    for name, r in results.items():
        t = r["test"]
        auc = f"{t['roc_auc']:.3f}" if t["roc_auc"] is not None else "n/a"
        log(f"{name:23s} TEST recall={t['recall']:.3f} precision={t['precision']:.3f} "
            f"f1={t['f1']:.3f} roc_auc={auc} cost={t['cost']:.0f}")

    # ---- 5b) which inputs matter? permutation importance of the frozen model on VALIDATION
    perm = permutation_importance(best, X["val"][config.FEATURE_COLUMNS], y["val"],
                                  scoring="average_precision", n_repeats=5,
                                  random_state=config.SEED)
    importance = pd.DataFrame({"feature": config.FEATURE_COLUMNS,
                               "importance_mean": perm.importances_mean,
                               "importance_std": perm.importances_std}) \
        .sort_values("importance_mean", ascending=False).reset_index(drop=True)
    log("top features (validation permutation importance): "
        + ", ".join(importance["feature"].head(5)))

    # ---- 6) save artifacts
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    prep_log = (json.loads(config.PREPARE_LOG.read_text(encoding="utf-8"))
                if config.PREPARE_LOG.exists() else {})
    run_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bundle = {
        "pipeline": best,
        "baseline_pipeline": logreg,
        "model_name": "hist_gradient_boosting",
        "best_params": best_params,
        "threshold": thr_hgb,
        "baseline_threshold": thr_logreg,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "feature_bounds": config.FEATURE_BOUNDS,
        "known_stations": sorted(X["train"]["station_name"].unique().tolist()),
        "split_info": split_info,
        "metrics": results,
        "trained_at_utc": run_time,
        "sklearn_version": sklearn.__version__,
        "raw_data_sha256": prep_log.get("raw_data_sha256"),
        "features_sha256": features_hash(features),
    }
    bundle["feature_importance"] = importance.to_dict(orient="records")
    joblib.dump(bundle, config.MODEL_PATH)
    importance.to_csv(config.IMPORTANCE_PATH, index=False)

    preds = []
    for split, scores in (("val", (persist_val, logreg_val, hgb_val)),
                          ("test", (persist_test, logreg_test, hgb_test))):
        part = X[split]
        preds.append(pd.DataFrame({
            "split": split,
            "date": part["date"].dt.strftime(D).to_numpy(),
            "station_name": part["station_name"].to_numpy(),
            "province": part["province"].to_numpy(),
            "target_month": part["target_month"].to_numpy(),
            "energy_today": part["energy_kwh"].to_numpy(),
            "energy_tomorrow": part["energy_next"].to_numpy(),
            "y_true": y[split],
            "score_persistence": scores[0], "score_logistic": scores[1], "score_model": scores[2],
        }))
    pd.concat(preds, ignore_index=True).to_csv(config.PREDICTIONS_PATH, index=False)

    run = {
        "timestamp_utc": run_time,
        "seed": config.SEED,
        "task": f"next-day station GHI < {config.POOR_DAY_KWH} kWh/m2 (poor solar day)",
        "split_protocol": "chronological, 1-day label embargo",
        "split_info": split_info,
        "cost_weights": {"FN": config.COST_FN, "FP": config.COST_FP},
        "models": {
            "persistence_rule": {"params": {"rule": f"energy_today < {config.POOR_DAY_KWH}"},
                                 "metrics": results["persistence_rule"]},
            "logistic_regression": {"params": {"max_iter": 2000, "threshold": thr_logreg},
                                    "metrics": results["logistic_regression"]},
            "hist_gradient_boosting": {"params": {**best_params, "threshold": thr_hgb},
                                       "tuning_on_val": tuning,
                                       "metrics": results["hist_gradient_boosting"]},
        },
        "selected_model": "hist_gradient_boosting",
        "permutation_importance_val_top10": importance.head(10).round(5).to_dict(orient="records"),
        "raw_data_sha256": bundle["raw_data_sha256"],
        "features_sha256": bundle["features_sha256"],
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
    }
    history = []
    if config.EXPERIMENT_LOG.exists():
        try:
            history = json.loads(config.EXPERIMENT_LOG.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = []
    history.append(run)
    config.EXPERIMENT_LOG.write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"saved {config.MODEL_PATH.relative_to(config.ROOT)}, "
        f"{config.PREDICTIONS_PATH.relative_to(config.ROOT)}, "
        f"{config.EXPERIMENT_LOG.relative_to(config.ROOT)} (run #{len(history)})")


if __name__ == "__main__":
    main()
