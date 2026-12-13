"""CS-808 dashboard - Pakistan next-day poor solar day alert.

    streamlit run app.py

Four views (as required): 1 Data Health & Provenance | 2 Interactive EDA |
3 Model & Decision Lab | 4 Live Scoring & Predictions.
All charts are interactive Plotly charts (hover for values, drag to zoom, double-click to reset).
The dashboard only READS files created by prepare.py / train.py. It never retrains.
"""
import datetime as dt
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config
from src.dashboard_utils import score, validate_inputs
from src.evaluation import metrics_at_threshold
from src.prepare import load_features, load_table

st.set_page_config(page_title="Pakistan Solar Alert | CS-808", page_icon="☀️", layout="wide")

# ------------------------------------------------------------------ constants
POOR = config.POOR_DAY_KWH
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Pre-monsoon",
           6: "Pre-monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Autumn", 11: "Autumn"}
SEASON_ORDER = ["Winter", "Spring", "Pre-monsoon", "Monsoon", "Autumn"]
MODEL_COLS = {"Persistence rule (naive)": "score_persistence",
              "Logistic regression (baseline)": "score_logistic",
              "HistGradientBoosting (model)": "score_model"}
CAVEATS = [
    "Trained on 9 World Bank / ESMAP stations in Pakistan, Oct 2014 - Apr 2017 only. "
    "Not validated for other places or for today's climate and air pollution.",
    f"Predicts whether TOMORROW's total solar energy on a flat surface will be < {POOR} kWh/m² "
    "(a poor solar day). It does not predict a specific panel's output or hourly power.",
    "Needs today's measurements from the station. Missing or out-of-range inputs are replaced "
    "by training medians, which makes the score less reliable.",
    "Planning aid only. It must NOT be used to automatically disconnect consumers, set "
    "electricity tariffs, or replace Pakistan Meteorological Department forecasts.",
]
DEFAULT_STATIONS = ["Lahore", "Karachi", "Islamabad"]
LABEL_POS = {"Islamabad": "top right", "Peshawar": "top left", "Lahore": "middle right",
             "Multan": "top center", "Bahawalpur": "bottom right", "Quetta": "middle left",
             "Khuzdar": "middle left", "Hyderabad": "middle right", "Karachi": "bottom left"}
NICE = {"energy_kwh": "Energy today", "energy_lag1": "Energy yesterday", "energy_lag2": "Energy 2 days ago",
        "energy_roll3": "3-day mean energy", "energy_roll7": "7-day mean energy",
        "energy_change_1d": "Energy change vs yesterday", "peak_ghi": "Peak sunlight today",
        "diffuse_fraction": "Diffuse light share (haze/cloud)", "midday_ghi_cv": "Midday cloud flicker",
        "temp_mean": "Mean temperature", "temp_range": "Day-night temperature range",
        "rh_mean": "Mean humidity", "rh_max": "Max humidity", "wind_mean": "Mean wind",
        "gust_max": "Max gust", "pressure_mean": "Air pressure", "pressure_change_1d": "Pressure change",
        "valid_slots": "Readings available", "cleaned_today": "Sensor cleaned today",
        "not_cleaned_today": "Sensor not cleaned", "target_month": "Month of tomorrow",
        "target_doy_sin": "Season (day-of-year sin)", "target_doy_cos": "Season (day-of-year cos)",
        "station_name": "Station", "province": "Province"}
SUN, AMBER, SKY, RED, GREEN, PURPLE, SLATE = ("#F08C00", "#FFB703", "#2E6FB7", "#D64545",
                                              "#2F9E5B", "#7A5CC4", "#64748B")
PALETTE = [SUN, SKY, GREEN, PURPLE, RED, "#14B8A6", "#A16207", "#DB2777", SLATE]
PROVINCE_COLORS = {"Punjab": SUN, "Sindh": SKY, "Khyber Pakhtunkhwa": GREEN,
                   "Balochistan": PURPLE, "Islamabad Capital Territory": RED}
STREAMLIT_VERSION = tuple(int(x) for x in st.__version__.split(".")[:2])

# ------------------------------------------------------------------ look and feel
st.markdown("""
<style>
.block-container {padding-top: 1.2rem;}
.hero {background: linear-gradient(115deg, #F08C00 0%, #FFB703 55%, #FFD166 100%);
       border-radius: 18px; padding: 22px 28px; color: #2B1600; margin-bottom: 14px;}
.hero h1 {font-size: 2.0rem; margin: 0 0 4px 0; color: #2B1600;}
.hero p {font-size: 1.02rem; margin: 0; color: #4A2A00;}
.hero .tag {display: inline-block; background: rgba(255,255,255,.55); border-radius: 999px;
            padding: 2px 12px; margin: 10px 6px 0 0; font-size: .85rem; font-weight: 600;}
.kpi-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
           gap: 12px; margin: 6px 0 14px 0;}
.kpi {background: #FFFFFF; border-radius: 14px; padding: 14px 16px; border: 1px solid #F1E4CC;
      border-left: 6px solid var(--c); box-shadow: 0 2px 8px rgba(120, 80, 0, .07);}
.kpi .lbl {font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; color: #6B7280;
           font-weight: 600;}
.kpi .val {font-size: 1.85rem; font-weight: 700; color: #1F2A37; line-height: 1.25;}
.kpi .sub {font-size: .82rem; color: #6B7280;}
.sec {border-left: 5px solid #F08C00; padding: 2px 0 2px 12px; margin: 18px 0 8px 0;}
.sec h3 {margin: 0; font-size: 1.25rem;}
.sec p {margin: 2px 0 0 0; color: #6B7280; font-size: .9rem;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {background: #FFF4E0; border-radius: 10px 10px 0 0; padding: 8px 16px;}
.stTabs [data-baseweb="tab"] p {font-size: 1rem; font-weight: 600;}
.stTabs [aria-selected="true"] {background: #F08C00;}
.stTabs [aria-selected="true"] p {color: #FFFFFF;}
.pill {display: inline-block; border-radius: 999px; padding: 3px 12px; font-weight: 700;
       font-size: .95rem;}
.pill.alert {background: #FDE2E2; color: #9B1C1C;}
.pill.ok {background: #DCF5E5; color: #14532D;}
</style>
""", unsafe_allow_html=True)


def kpis(items):
    """Row of KPI cards. items = [(label, value, sub-text, colour), ...]"""
    cards = "".join(f'<div class="kpi" style="--c:{colour}"><div class="lbl">{label}</div>'
                    f'<div class="val">{value}</div><div class="sub">{sub}</div></div>'
                    for label, value, sub, colour in items)
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def section(title, subtitle=""):
    st.markdown(f'<div class="sec"><h3>{title}</h3><p>{subtitle}</p></div>', unsafe_allow_html=True)


def show(fig, height=380):
    """Render a Plotly figure full-width with the dashboard style (old and new Streamlit)."""
    fig.update_layout(height=int(height * 0.85), margin=dict(l=10, r=10, t=50, b=8), template="plotly_white",
                      colorway=PALETTE, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13), title_font=dict(size=16), title_x=0.0,
                      hoverlabel=dict(bgcolor="white", font_size=13))
    if STREAMLIT_VERSION >= (1, 46):          # newer Streamlit: `width`; older: use_container_width
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ loading (cached)
@st.cache_data
def get_features():
    return load_features()


@st.cache_data
def get_prepare_log():
    return json.loads(config.PREPARE_LOG.read_text(encoding="utf-8"))


@st.cache_data
def get_coverage():
    return load_table("coverage")


@st.cache_data
def get_predictions():
    return pd.read_csv(config.PREDICTIONS_PATH)


@st.cache_data
def get_stations():
    return pd.read_csv(config.STATIONS_FILE)


@st.cache_resource
def get_bundle():
    return joblib.load(config.MODEL_PATH)


needed = [config.FEATURES_DB, config.PREPARE_LOG, config.MODEL_PATH, config.PREDICTIONS_PATH]
missing_files = [p.name for p in needed if not p.exists()]
if missing_files:
    st.error(f"Missing generated files: {missing_files}. Run `python src/prepare.py` and "
             "`python src/train.py` from the repository root first.")
    st.stop()

features = get_features()
recon = get_prepare_log()
coverage = get_coverage()
preds = get_predictions()
bundle = get_bundle()
stations_ref = get_stations()
features = features.assign(season=features["target_month"].map(SEASONS))
preds = preds.assign(season=preds["target_month"].map(SEASONS))
provinces = sorted(features["province"].unique())
thresholds = {"score_persistence": 0.5, "score_logistic": bundle["baseline_threshold"],
              "score_model": bundle["threshold"]}
test_part = preds[preds["split"] == "test"]
test_metrics = {col: metrics_at_threshold(test_part["y_true"], test_part[col], thr)
                for col, thr in thresholds.items()}
best, base = test_metrics["score_model"], test_metrics["score_persistence"]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## ☀️ About this project")
    st.markdown(
        f"**Question:** will tomorrow be a *poor solar day* (< {POOR} kWh/m²) at a station?\n\n"
        "**Data:** World Bank / ESMAP *Pakistan Solar Radiation Measurement Data*, "
        "10-minute readings from 9 stations, CC BY 4.0.\n\n"
        "**Pipeline:** `prepare.py` (contract + SQL) → `train.py` (leakage-safe) → "
        "`pytest` (18 tests) → this dashboard.")
    st.markdown("---")
    st.markdown(f"**Model:** HistGradientBoosting · threshold **{bundle['threshold']:.2f}** "
                f"(chosen on validation)\n\n**Trained:** {bundle['trained_at_utc'][:16].replace('T', ' ')} UTC"
                f"\n\n**scikit-learn:** {bundle['sklearn_version']}")
    st.markdown("---")
    st.caption("Tip: hover any chart for exact values, drag to zoom, double-click to reset.")

# ------------------------------------------------------------------ hero + results strip
st.markdown(
    f'<div class="hero"><h1>☀️ Pakistan Solar: next-day poor solar day alert</h1>'
    f'<p>Will tomorrow\'s solar energy at a station drop below <b>{POOR} kWh/m²</b> '
    f'(clouds, smog, fog, dust, monsoon)? Real measurements, leakage-safe model, live predictions.</p>'
    f'<span class="tag">9 stations</span><span class="tag">{recon["raw_rows"]:,} readings</span>'
    f'<span class="tag">{recon["date_min"]} → {recon["date_max"]}</span>'
    f'<span class="tag">World Bank / ESMAP · CC BY 4.0</span></div>', unsafe_allow_html=True)
kpis([
    ("Poor days caught (test recall)", f"{best['recall']:.0%}",
     f"{best['tp']} of {best['positives']} poor days", SUN),
    ("Alerts that were right (precision)", f"{best['precision']:.0%}",
     f"{best['tp']} of {best['tp'] + best['fp']} alerts", SKY),
    ("Decision cost vs baseline", f"{best['cost']:.0f} vs {base['cost']:.0f}",
     f"{(base['cost'] - best['cost']) / base['cost']:.0%} lower than 'tomorrow = today'", GREEN),
    ("ROC-AUC (test)", f"{best['roc_auc']:.3f}", f"baseline {base['roc_auc']:.3f}", PURPLE),
])

tab1, tab2, tab3, tab4 = st.tabs(["🩺 1 · Data Health", "🔎 2 · Explore (EDA)",
                                  "🎛️ 3 · Model & Decision Lab", "🔮 4 · Live Scoring"])

# ================================================================== TAB 1
with tab1:
    section("Source, grain and keys", "Where the data comes from and what one row means")
    st.markdown(
        "- **Source:** World Bank / ESMAP, *Pakistan - Solar Radiation Measurement Data* "
        "(energydata.info), quality-controlled CSVs, licence **CC BY 4.0**\n"
        f"- **Raw grain:** one row = one station × one 10-minute interval "
        f"({len(recon['raw_rows_per_station'])} station files)\n"
        "- **Prepared grain:** one row = one station × one calendar day "
        "(primary key `station_key, date`; foreign key `station_key` → `stations`)\n"
        f"- **Raw data SHA-256:** `{recon['raw_data_sha256'][:16]}...`")
    kpis([
        ("Raw 10-minute readings", f"{recon['raw_rows']:,}", "9 station files", SUN),
        ("Station-days", f"{recon['feature_rows']:,}", "after SQL aggregation + join", SKY),
        ("Complete days", f"{recon['days_with_energy']:,}",
         f"of {recon['feature_rows']:,} (≥ {config.MIN_VALID_SLOTS}/144 readings)", GREEN),
        ("Days with a label", f"{recon['feature_rows_with_label']:,}",
         f"{recon['feature_rows_without_label']} without (tomorrow missing)", PURPLE),
    ])

    cmap, ctab = st.columns([3, 2])
    with cmap:
        days = coverage.groupby("station_name")[["days_present", "days_complete"]].sum().reset_index()
        st_map = stations_ref.merge(days, on="station_name", how="left")
        st_map["complete_pct"] = 100 * st_map["days_complete"] / st_map["days_present"]
        fig = px.scatter(st_map, x="map_lon", y="map_lat", size="days_complete", color="province",
                         text="station_name", color_discrete_map=PROVINCE_COLORS, size_max=34,
                         hover_name="station_name",
                         hover_data={"days_complete": True, "complete_pct": ":.1f", "map_lat": False,
                                     "map_lon": False, "province": True},
                         labels={"map_lon": "longitude (°E)", "map_lat": "latitude (°N)"},
                         title="Where the 9 stations are (bubble size = complete days)")
        for tr in fig.data:
            tr.textposition = [LABEL_POS.get(t, "top center") for t in tr.text]
        fig.update_xaxes(range=[60.5, 78], dtick=2, gridcolor="#EFE6D6")
        fig.update_yaxes(range=[23.5, 36.5], dtick=2, gridcolor="#EFE6D6", scaleanchor="x", scaleratio=1)
        fig.update_layout(legend=dict(orientation="h", y=-0.15), plot_bgcolor="#FBF6EC")
        show(fig, height=440)
    with ctab:
        section("Data contract checks", "Re-checked automatically by pytest")
        for name, ok in recon["contract_checks"].items():
            st.markdown(f'<span class="pill {"ok" if ok else "alert"}">{"PASS" if ok else "FAIL"}</span>'
                        f'&nbsp; {name.replace("_", " ")}', unsafe_allow_html=True)
        caught = pd.DataFrame([
            ("'NaN' text (missing code) → NaN", f"{sum(recon['missing_code_values'].values()):,}"),
            ("Out-of-range → NaN (pressure 599.9 hPa)", f"{sum(recon['out_of_bounds_set_to_nan'].values()):,}"),
            ("Modeled (not measured) DNI/DHI → NaN", f"{recon['dni_dhi_modeled_set_to_nan']:,}"),
            ("ghi_rsi column absent → NaN, not 0",
             ", ".join(recon["optional_column_absent"].get("ghi_rsi", [])) or "none"),
        ], columns=["What the contract caught", "Count"])
        st.dataframe(caught, hide_index=True)

    section("Row reconciliation", "No row vanishes silently: every step is counted")
    r1, r2 = st.columns([3, 2])
    with r1:
        recon_table = pd.DataFrame([
            ("Raw 10-minute readings (9 files)", recon["raw_rows"]),
            ("Dropped: unparseable timestamp", -recon["rows_dropped_bad_time"]),
            ("After data contract", recon["rows_after_contract"]),
            ("Dropped: duplicate (station, time)", -recon["duplicate_station_time_removed"]),
            ("Readings whose station is not in the reference table",
             recon["orphan_readings_station_not_in_reference"]),
            ("Station-days after SQL GROUP BY + JOIN stations", recon["daily_rows_after_join"]),
            (f"  complete days (>= {config.MIN_VALID_SLOTS} of 144 readings)", recon["days_with_energy"]),
            ("  with a label for tomorrow (used for modelling)", recon["feature_rows_with_label"]),
            ("  without a label: tomorrow missing (kept, flagged)", recon["feature_rows_without_label"]),
        ], columns=["Step", "Rows"])
        st.dataframe(recon_table, hide_index=True)
    with r2:
        per_station = pd.Series(recon["raw_rows_per_station"]).sort_values()
        fig = px.bar(x=per_station.values, y=per_station.index.str.title(), orientation="h",
                     text=[f"{v:,}" for v in per_station.values], color_discrete_sequence=[SUN],
                     labels={"x": "raw 10-minute readings", "y": ""}, title="Raw readings per station")
        show(fig, height=330)

    section("Missingness by column and by period", "NaN is kept as NaN, never filled with 0")
    m1, m2 = st.columns(2)
    with m1:
        raw_n = recon["raw_rows"]
        raw_missing = (pd.Series({c: recon["missing_code_values"].get(c, 0)
                                  + recon["out_of_bounds_set_to_nan"].get(c, 0)
                                  for c in config.NUMERIC_RAW}) / raw_n * 100).sort_values()
        fig = px.bar(x=raw_missing.values, y=raw_missing.index, orientation="h",
                     text=[f"{v:.1f}%" for v in raw_missing.values], color_discrete_sequence=[RED],
                     labels={"x": f"% of {raw_n:,} raw readings missing/invalid", "y": ""},
                     title="By column: raw 10-minute data (ghi_rsi absent in 2 files)")
        fig.update_xaxes(range=[0, max(raw_missing.max() * 1.25, 5)])
        show(fig, height=380)
    with m2:
        cov = coverage[coverage.groupby("year_month")["readings"].transform("max") > config.SLOTS_PER_DAY]
        grid = cov.assign(pct=100 * cov["days_complete"] / cov["days_present"]) \
            .pivot(index="station_name", columns="year_month", values="pct")
        fig = px.imshow(grid, color_continuous_scale="RdYlGn", zmin=0, zmax=100, aspect="auto",
                        labels={"x": "month", "y": "", "color": "% complete"},
                        title="By period: % complete days per station and month")
        show(fig, height=380)
    with st.expander("More data-health detail: daily feature-table missingness and operator comments",
                     expanded=False):
        e1, e2 = st.columns(2)
        with e1:
            feat_missing = (features[config.NUMERIC_FEATURES].isna().mean() * 100).sort_values()
            feat_missing = feat_missing[feat_missing > 0]
            fig = px.bar(x=feat_missing.values, y=feat_missing.index, orientation="h",
                         text=[f"{v:.1f}%" for v in feat_missing.values], color_discrete_sequence=[AMBER],
                         labels={"x": f"% of {len(features):,} station-days missing", "y": ""},
                         title="Daily feature table")
            fig.update_xaxes(range=[0, max(feat_missing.max() * 1.25, 5)])
            show(fig, height=440)
        with e2:
            flags = pd.Series(recon["comment_flags"]).rename(lambda s: s.replace("flag_", "").replace("_", " "))
            fig = px.bar(x=flags.values, y=flags.index, orientation="h", text=[f"{v:,}" for v in flags.values],
                         color_discrete_sequence=[SKY], title="Why data is missing: operator comments",
                         labels={"x": "10-minute readings with this comment", "y": ""})
            show(fig, height=440)

# ================================================================== TAB 2
with tab2:
    section("Filters", "Every KPI and chart below follows these filters")
    f1, f2, f3, f4 = st.columns([2, 2, 3, 2])
    dmin, dmax = features["date"].min().date(), features["date"].max().date()
    with f1:
        date_range = st.date_input("📅 Date window", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    with f2:
        prov_sel = st.multiselect("🗺️ Province", provinces, default=provinces)
    with f3:
        options = sorted(features.loc[features["province"].isin(prov_sel), "station_name"].unique())
        default = [s for s in DEFAULT_STATIONS if s in options] or options[:3]
        stations_sel = st.multiselect("📍 Stations (line chart)", options, default=default)
    with f4:
        seasons_sel = st.multiselect("🌦️ Season", SEASON_ORDER, default=SEASON_ORDER)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start, end = pd.Timestamp(dmin), pd.Timestamp(dmax)
    view = features[(features["date"] >= start) & (features["date"] <= end)
                    & features["province"].isin(prov_sel) & features["season"].isin(seasons_sel)]
    comp = view[view["energy_kwh"].notna()]

    if comp.empty:
        st.warning("No complete days match the filters.")
    else:
        n, n_complete = len(view), len(comp)
        n_poor = int((comp["energy_kwh"] < POOR).sum())
        kpis([
            ("Station-days in filter", f"{n:,}", f"{view['station_name'].nunique()} stations", SUN),
            ("Complete days", f"{n_complete:,}", f"{100 * n_complete / n:.1f}% of {n:,}", GREEN),
            (f"Poor solar days (< {POOR})", f"{100 * n_poor / n_complete:.1f}%",
             f"{n_poor:,} of {n_complete:,} complete days", RED),
            ("Median daily energy", f"{comp['energy_kwh'].median():.2f}", "kWh/m² per day", SKY),
        ])

        heat = comp.pivot_table(index="station_name", columns="date", values="energy_kwh")
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Inferno", zmin=0, zmax=9,
                        labels={"x": "", "y": "", "color": "kWh/m²"},
                        title="☀️ Solar fingerprint: energy of every station on every day "
                              "(dark = poor solar day, bright = sunny)")
        show(fig, height=360)

        c1, c2 = st.columns(2)
        with c1:
            monthly = (comp[comp["station_name"].isin(stations_sel)]
                       .groupby(["station_name", pd.Grouper(key="date", freq="MS")])["energy_kwh"]
                       .mean().reset_index())
            fig = px.line(monthly, x="date", y="energy_kwh", color="station_name", markers=True,
                          labels={"energy_kwh": "mean daily energy (kWh/m²)", "date": "",
                                  "station_name": "station"},
                          title="Monthly mean of daily solar energy (selected stations)")
            fig.add_hline(y=POOR, line_dash="dash", line_color=RED,
                          annotation_text=f"poor-day limit {POOR}")
            fig.update_yaxes(rangemode="tozero")
            fig.update_layout(legend=dict(orientation="h", y=-0.15))
            show(fig)
        with c2:
            by_st = comp.groupby(["station_name", "province"])["energy_kwh"].agg(
                rate=lambda s: (s < POOR).mean() * 100, n="size").reset_index().sort_values("rate")
            fig = px.bar(by_st, x="rate", y="station_name", orientation="h", color="province",
                         color_discrete_map=PROVINCE_COLORS, hover_data={"n": True},
                         text=[f"{r:.0f}%  (n={c})" for r, c in zip(by_st["rate"], by_st["n"])],
                         labels={"rate": "% of complete days that are poor", "station_name": "",
                                 "n": "complete days"},
                         title="How often each station has a poor solar day")
            fig.update_xaxes(range=[0, 100])
            fig.update_layout(legend=dict(orientation="h", y=-0.15), yaxis={"categoryorder": "total ascending"})
            show(fig)

        pair = view[["rh_mean", "energy_next", "station_name"]].dropna()
        fig = px.scatter(pair, x="rh_mean", y="energy_next", color="station_name", opacity=0.5,
                         labels={"rh_mean": "today's mean humidity (%)",
                                 "energy_next": "tomorrow's energy (kWh/m²)", "station_name": "station"},
                         title=f"Humid today → less sun tomorrow? (n = {len(pair):,} days)")
        fig.add_hline(y=POOR, line_dash="dash", line_color=RED)
        fig.update_xaxes(range=[0, 100])
        fig.update_yaxes(rangemode="tozero")
        fig.update_traces(marker_size=5)
        show(fig, height=360)

# ================================================================== TAB 3
with tab3:
    section("Baseline vs model", "Same chronological split and preprocessing; thresholds frozen on validation")
    rows = []
    for label, col in MODEL_COLS.items():
        for split in ("val", "test"):
            part = preds[preds["split"] == split]
            m = metrics_at_threshold(part["y_true"], part[col], thresholds[col])
            rows.append({"model": label, "split": split, "n days": m["n"],
                         "threshold": round(thresholds[col], 2), "precision": m["precision"],
                         "recall": m["recall"], "f1": m["f1"], "ROC-AUC": m["roc_auc"],
                         "PR-AUC": m["pr_auc"], "cost (3*FN+FP)": m["cost"]})
    comp_table = pd.DataFrame(rows)
    b1, b2 = st.columns([3, 2])
    with b1:
        plot_df = comp_table.melt(id_vars=["model", "split"], value_vars=["precision", "recall", "f1"],
                                  var_name="metric")
        fig = px.bar(plot_df, x="metric", y="value", color="model", barmode="group", facet_col="split",
                     text_auto=".2f", color_discrete_sequence=["#A0AEC0", SKY, SUN],
                     title="Validation vs held-out test")
        fig.update_yaxes(range=[0, 1])
        fig.update_layout(legend=dict(orientation="h", y=-0.2))
        show(fig, height=380)
    with b2:
        cost_df = comp_table[comp_table["split"] == "test"].assign(
            model=lambda d: d["model"].str.replace(r" \(.*\)", "", regex=True)
            .str.replace("HistGradientBoosting", "Gradient boosting"))
        fig = px.bar(cost_df, x="model", y="cost (3*FN+FP)", text_auto=".0f",
                     color="model", color_discrete_sequence=["#A0AEC0", SKY, SUN],
                     title="Test decision cost (lower is better)")
        fig.update_layout(showlegend=False, xaxis_title="")
        fig.update_xaxes(tickangle=0, tickfont=dict(size=12))
        show(fig, height=380)
    st.dataframe(comp_table.style.format(precision=3), hide_index=True)
    si = bundle["split_info"]
    st.caption(f"Train {si['train']['start']}..{si['train']['end']} · validation "
               f"{si['val']['start']}..{si['val']['end']} · test {si['test']['start']}..{si['test']['end']}. "
               "Test was scored once. All numbers are recomputed from outputs/predictions.csv.")

    section("Decision lab", "Move the threshold and watch precision, recall and cost change live")
    d1, d2, d3 = st.columns(3)
    with d1:
        lab_model = st.selectbox("Model", list(MODEL_COLS.keys()), index=2)
    with d2:
        lab_split = st.radio("Split", ["val", "test"], horizontal=True)
    with d3:
        thr = st.slider("🎚️ Alert threshold", 0.01, 0.99, float(round(bundle["threshold"], 2)), 0.01)
    col = MODEL_COLS[lab_model]
    part = preds[preds["split"] == lab_split]
    m = metrics_at_threshold(part["y_true"], part[col], thr)
    kpis([
        ("Precision", f"{m['precision']:.3f}", f"{m['tp']} of {m['tp'] + m['fp']} alerts correct", SKY),
        ("Recall", f"{m['recall']:.3f}", f"{m['tp']} of {m['positives']} poor days caught", SUN),
        ("F1", f"{m['f1']:.3f}", "balance of precision and recall", PURPLE),
        ("Cost = 3·FN + 1·FP", f"{m['cost']:.0f}", f"missed {m['fn']} · false alarms {m['fp']}", RED),
    ])
    if col == "score_persistence":
        st.info("The persistence rule outputs only 0 or 1, so every threshold gives the same result.")
    c1, c2 = st.columns(2)
    with c1:
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Oranges",
                        x=["predicted normal", "predicted POOR"], y=["actually normal", "actually POOR"],
                        title=f"Confusion matrix ({lab_split}, n = {m['n']:,})")
        fig.update_coloraxes(showscale=False)
        fig.update_traces(textfont_size=20)
        show(fig)
    with c2:
        grid_t = np.round(np.arange(0.01, 1.0, 0.01), 2)
        curve = pd.DataFrame([metrics_at_threshold(part["y_true"], part[col], t) for t in grid_t])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grid_t, y=curve["precision"], name="precision", line=dict(color=SKY, width=3)))
        fig.add_trace(go.Scatter(x=grid_t, y=curve["recall"], name="recall", line=dict(color=SUN, width=3)))
        fig.add_trace(go.Scatter(x=grid_t, y=curve["cost"], name="cost", yaxis="y2",
                                 line=dict(color=SLATE, dash="dot")))
        fig.add_vline(x=thr, line_color=RED, line_width=2, annotation_text="your threshold")
        fig.update_layout(title="Precision / recall / cost vs threshold", xaxis_title="threshold",
                          yaxis=dict(range=[0, 1.02], title="precision / recall"),
                          yaxis2=dict(overlaying="y", side="right", title="cost", showgrid=False, tickmode="array",
                                     tickvals=list(np.linspace(0, float(curve["cost"].max()), 5).round(-1)),
                                     range=[0, float(curve["cost"].max()) * 1.05]),
                          legend=dict(orientation="h", y=-0.2))
        show(fig)

    section("Subgroup error audit", "Where does the model fail? (at the threshold above)")
    group_by = st.radio("Group by", ["station_name", "province", "season"], horizontal=True)
    audit = []
    for g, sub in part.groupby(group_by):
        mm = metrics_at_threshold(sub["y_true"], sub[col], thr)
        audit.append({group_by: g, "n days": mm["n"], "poor days": mm["positives"],
                      "recall": mm["recall"] if mm["positives"] else np.nan,
                      "precision": mm["precision"] if (mm["tp"] + mm["fp"]) else np.nan,
                      "missed (FN)": mm["fn"], "false alarms (FP)": mm["fp"]})
    audit = pd.DataFrame(audit).sort_values("recall")
    a1, a2 = st.columns([3, 2])
    with a1:
        st.dataframe(audit.style.format(precision=3), hide_index=True)
    with a2:
        shown = audit.dropna(subset=["recall"])
        fig = px.bar(shown, x="recall", y=group_by, orientation="h", color="recall",
                     color_continuous_scale=["#D64545", "#FFB703", "#2F9E5B"], range_color=[0, 1],
                     hover_data={"poor days": True, "n days": True},
                     text=[f"{r:.2f}" for r in shown["recall"]], title="Recall by group")
        fig.add_vline(x=m["recall"], line_dash="dash", line_color=SLATE, annotation_text=f"overall {m['recall']:.2f}",
                      annotation_position="bottom right")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, 1.12])
        fig.update_coloraxes(showscale=False)
        show(fig, height=360)
    st.caption("Empty recall = no poor days in that group. Sunny stations (Hyderabad, Karachi, "
               "Khuzdar, Quetta) have very few poor days, so their numbers are lower and unstable.")

    st.divider()
    with st.expander("📈 More results on the held-out test set: ROC / PR curves, feature importance, prediction timeline, calibration, month by month", expanded=False):
        section("How good is the model? (held-out test set, Sep 2016 - Apr 2017)",
                f"{best['n']:,} station-days never seen during training or tuning · {best['positives']} were poor solar days")
        o1, o2 = st.columns(2)
        with o1:
            fig = go.Figure()
            for col, name, colour in (("score_persistence", "Persistence (tomorrow = today)", "#A0AEC0"),
                                      ("score_logistic", "Logistic regression", SKY),
                                      ("score_model", "Gradient boosting (selected)", SUN)):
                fpr, tpr, _ = roc_curve(test_part["y_true"], test_part[col])
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=colour, width=3),
                                         name=f"{name}  AUC {test_metrics[col]['roc_auc']:.3f}"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="random guess",
                                     line=dict(color="#CBD5E1", dash="dash")))
            fig.update_layout(title="ROC curves: higher and further left is better",
                              xaxis_title="false alarm rate", yaxis_title="poor days caught (recall)",
                              legend=dict(orientation="h", y=-0.25))
            show(fig, height=420)
        with o2:
            fig = go.Figure()
            for col, name, colour in (("score_logistic", "Logistic regression", SKY),
                                      ("score_model", "Gradient boosting (selected)", SUN)):
                prec, rec, _ = precision_recall_curve(test_part["y_true"], test_part[col])
                fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", line=dict(color=colour, width=3),
                                         name=f"{name}  PR-AUC {test_metrics[col]['pr_auc']:.3f}"))
            fig.add_trace(go.Scatter(x=[base["recall"]], y=[base["precision"]], mode="markers",
                                     marker=dict(size=14, color="#718096", symbol="diamond"),
                                     name="Persistence rule (one point)"))
            fig.add_trace(go.Scatter(x=[best["recall"]], y=[best["precision"]], mode="markers",
                                     marker=dict(size=16, color=RED, symbol="star"),
                                     name=f"Chosen threshold {bundle['threshold']:.2f}"))
            fig.add_hline(y=best["prevalence"], line_dash="dot", line_color="#CBD5E1",
                          annotation_text=f"share of poor days {best['prevalence']:.0%}")
            fig.update_layout(title="Precision-recall: how many alerts are right at each catch rate",
                              xaxis_title="recall (poor days caught)", yaxis_title="precision (alerts right)",
                              yaxis_range=[0, 1.02], legend=dict(orientation="h", y=-0.25))
            show(fig, height=420)

        o3, o4 = st.columns(2)
        with o3:
            cm = np.array([[best["tn"], best["fp"]], [best["fn"], best["tp"]]])
            pct = cm / cm.sum() * 100
            fig = px.imshow(cm, color_continuous_scale="Oranges",
                            x=["predicted normal", "predicted POOR"], y=["actually normal", "actually POOR"],
                            title="Confusion matrix: selected model on test")
            fig.update_traces(text=[[f"{cm[i, j]:,}<br>({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)],
                              texttemplate="%{text}", textfont_size=18)
            fig.update_coloraxes(showscale=False)
            show(fig, height=400)
            st.caption(f"Correct: {best['tn'] + best['tp']:,} of {best['n']:,} days "
                       f"({(best['tn'] + best['tp']) / best['n']:.0%}). Missed poor days: {best['fn']} · "
                       f"false alarms: {best['fp']}.")
        with o4:
            imp = pd.DataFrame(bundle.get("feature_importance", []))
            if imp.empty:
                st.info("Feature importance not found: re-run `python src/train.py`.")
            else:
                top = imp.head(12).iloc[::-1].assign(label=lambda d: d["feature"].map(NICE).fillna(d["feature"]))
                fig = px.bar(top, x="importance_mean", y="label", orientation="h", error_x="importance_std",
                             color="importance_mean", color_continuous_scale=["#FFE8B0", SUN, "#9A3412"],
                             labels={"importance_mean": "drop in PR-AUC when the input is shuffled", "label": ""},
                             title="What drives the prediction? (permutation importance, validation)")
                fig.update_coloraxes(showscale=False)
                show(fig, height=400)
                st.caption("Shuffling a top input destroys more accuracy, so the model relies on it more. "
                           "Computed in train.py on the validation set, not on test.")

        section("Prediction vs reality, day by day", "Pick a station: tomorrow's measured energy (top) "
                                                    "and the model's alert probability (bottom) on the test period")
        tl_station = st.selectbox("📍 Station", sorted(test_part["station_name"].unique()),
                                  index=sorted(test_part["station_name"].unique()).index("Lahore")
                                  if "Lahore" in set(test_part["station_name"]) else 0)
        tl = test_part[test_part["station_name"] == tl_station].copy()
        tl["date"] = pd.to_datetime(tl["date"])
        tl["tomorrow"] = tl["date"] + pd.Timedelta(days=1)
        tl["alert"] = tl["score_model"] >= bundle["threshold"]
        tl["outcome"] = np.select([tl["alert"] & (tl["y_true"] == 1), ~tl["alert"] & (tl["y_true"] == 1),
                                   tl["alert"] & (tl["y_true"] == 0)],
                                  ["caught poor day", "missed poor day", "false alarm"], default="correct normal")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.6, 0.4])
        fig.add_trace(go.Scatter(x=tl["tomorrow"], y=tl["energy_tomorrow"], mode="lines", name="measured energy",
                                 line=dict(color="#94A3B8", width=1.5)), row=1, col=1)
        for outcome, colour, symbol in (("caught poor day", GREEN, "circle"), ("missed poor day", RED, "x"),
                                        ("false alarm", AMBER, "triangle-up")):
            sub = tl[tl["outcome"] == outcome]
            fig.add_trace(go.Scatter(x=sub["tomorrow"], y=sub["energy_tomorrow"], mode="markers", name=outcome,
                                     marker=dict(color=colour, size=9, symbol=symbol)), row=1, col=1)
        fig.add_hline(y=POOR, line_dash="dash", line_color=RED, row=1, col=1)
        fig.add_trace(go.Bar(x=tl["tomorrow"], y=tl["score_model"], name="alert probability",
                             marker_color=np.where(tl["alert"], SUN, "#CBD5E1"), showlegend=False), row=2, col=1)
        fig.add_hline(y=bundle["threshold"], line_dash="dot", line_color=SLATE, row=2, col=1)
        fig.update_yaxes(title_text="kWh/m²", rangemode="tozero", row=1, col=1)
        fig.update_yaxes(title_text="probability", range=[0, 1], row=2, col=1)
        tl_m = metrics_at_threshold(tl["y_true"], tl["score_model"], bundle["threshold"])
        fig.update_layout(title=f"{tl_station}: caught {tl_m['tp']} of {tl_m['positives']} poor days, "
                                f"{tl_m['fp']} false alarms", legend=dict(orientation="h", y=-0.12))
        show(fig, height=520)

        o5, o6 = st.columns(2)
        with o5:
            bins = pd.cut(test_part["score_model"], bins=np.linspace(0, 1, 11), include_lowest=True)
            cal = test_part.groupby(bins, observed=True).agg(predicted=("score_model", "mean"),
                                                             observed=("y_true", "mean"),
                                                             n=("y_true", "size")).reset_index(drop=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfectly honest",
                                     line=dict(color="#CBD5E1", dash="dash")))
            fig.add_trace(go.Scatter(x=cal["predicted"], y=cal["observed"], mode="lines+markers", name="model",
                                     marker=dict(size=np.clip(cal["n"] / 15, 6, 30), color=SUN),
                                     line=dict(color=SUN, width=3), customdata=cal["n"],
                                     hovertemplate="said %{x:.0%} → really %{y:.0%} (n=%{customdata})<extra></extra>"))
            fig.update_layout(title="Calibration: when the model says 70 %, is it really 70 %?",
                              xaxis_title="predicted probability", yaxis_title="share that were really poor",
                              xaxis_range=[0, 1], yaxis_range=[0, 1], legend=dict(orientation="h", y=-0.25))
            show(fig, height=400)
        with o6:
            mon = []
            for mth, sub in test_part.groupby(pd.to_datetime(test_part["date"]).dt.to_period("M")):
                mm = metrics_at_threshold(sub["y_true"], sub["score_model"], bundle["threshold"])
                mon.append({"month": str(mth), "poor days": mm["positives"],
                            "recall": mm["recall"] if mm["positives"] else np.nan,
                            "precision": mm["precision"] if (mm["tp"] + mm["fp"]) else np.nan})
            mon = pd.DataFrame(mon)
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=mon["month"], y=mon["poor days"], name="poor days", marker_color="#FDE2B0"),
                          secondary_y=False)
            fig.add_trace(go.Scatter(x=mon["month"], y=mon["recall"], name="recall", mode="lines+markers",
                                     line=dict(color=SUN, width=3)), secondary_y=True)
            fig.add_trace(go.Scatter(x=mon["month"], y=mon["precision"], name="precision", mode="lines+markers",
                                     line=dict(color=SKY, width=3)), secondary_y=True)
            fig.update_yaxes(title_text="poor days", secondary_y=False, rangemode="tozero")
            fig.update_yaxes(title_text="recall / precision", range=[0, 1.05], tickmode="array",
                             tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%", showgrid=False, secondary_y=True)
            fig.update_layout(title="Month by month on test: strong in winter, weak in spring/monsoon",
                              legend=dict(orientation="h", y=-0.25))
            show(fig, height=400)


# ================================================================== TAB 4
with tab4:
    st.caption(f"Uses the saved model `outputs/{config.MODEL_PATH.name}` only; nothing is retrained here.")
    with st.expander("⚠️ Scope caveats (from SYSTEM_CARD.md)", expanded=True):
        for c in CAVEATS:
            st.markdown(f"- {c}")

    section("A) What did the model predict?", "Pick a day: see tomorrow's prediction for all 9 stations "
                                              "and what really happened")
    p_dates = sorted(preds["date"].unique())
    test_dates = [d for d in p_dates if d >= config.TEST_START]
    day = st.select_slider("📅 Day the prediction was made", options=p_dates,
                           value=test_dates[min(100, len(test_dates) - 1)] if test_dates else p_dates[-1])
    day_rows = preds[preds["date"] == day].merge(
        stations_ref[["station_name", "map_lat", "map_lon"]], on="station_name", how="left")
    alert = day_rows["score_model"] >= bundle["threshold"]
    day_rows = day_rows.assign(
        probability=day_rows["score_model"],
        prediction=np.where(alert, "ALERT: poor day", "normal"),
        actual=np.where(day_rows["y_true"] == 1, "was poor", "was normal"),
        result=np.where(alert == (day_rows["y_true"] == 1), "✅ correct", "❌ wrong"))
    tomorrow = (pd.Timestamp(day) + pd.Timedelta(days=1)).date()
    n_right = int((day_rows["result"] == "✅ correct").sum())
    kpis([
        ("Forecast for", f"{tomorrow}", f"made on {day} ({day_rows['split'].iloc[0]} split)", SUN),
        ("Stations on alert", f"{int(alert.sum())} / {len(day_rows)}", "poor solar day expected", RED),
        ("Actually poor", f"{int(day_rows['y_true'].sum())} / {len(day_rows)}", "measured next day", SKY),
        ("Correct predictions", f"{n_right} / {len(day_rows)}", "prediction vs reality", GREEN),
    ])
    mc1, mc2 = st.columns([1, 1])
    with mc1:
        fig = px.scatter(day_rows, x="map_lon", y="map_lat", color="probability",
                         size=np.full(len(day_rows), 20), size_max=26, hover_name="station_name",
                         hover_data={"probability": ":.0%", "prediction": True, "actual": True,
                                     "energy_tomorrow": ":.2f", "map_lat": False, "map_lon": False},
                         text="station_name", range_color=[0, 1],
                         color_continuous_scale=["#2F9E5B", "#FFB703", "#D64545"],
                         labels={"map_lon": "longitude (°E)", "map_lat": "latitude (°N)"},
                         title=f"Chance of a poor solar day on {tomorrow} (green = sunny, red = poor)")
        for tr in fig.data:
            tr.textposition = [LABEL_POS.get(t, "top center") for t in tr.text]
        fig.update_xaxes(range=[60.5, 78], dtick=2, gridcolor="#EFE6D6")
        fig.update_yaxes(range=[23.5, 36.5], dtick=2, gridcolor="#EFE6D6", scaleanchor="x", scaleratio=1)
        fig.update_coloraxes(colorbar=dict(title="chance", tickformat=".0%"))
        fig.update_layout(plot_bgcolor="#FBF6EC")
        show(fig, height=470)
    with mc2:
        tbl = day_rows[["station_name", "probability", "prediction", "energy_tomorrow", "actual", "result"]] \
            .sort_values("probability", ascending=False) \
            .rename(columns={"station_name": "station", "probability": "chance",
                             "prediction": "model says", "energy_tomorrow": "kWh/m²",
                             "actual": "reality", "result": "✓"})
        tbl["model says"] = tbl["model says"].str.replace("ALERT: poor day", "ALERT")
        st.dataframe(tbl.style.format({"chance": "{:.0%}", "kWh/m²": "{:.2f}"}),
                     hide_index=True, height=370)
        st.caption(f"Alert if chance ≥ {bundle['threshold']:.0%} (chosen on validation). "
                   "'energy_tomorrow' = what was actually measured (kWh/m²).")

    section("B) Live prediction", "Enter today's numbers (or upload a CSV) and score them with the saved model")
    med = features[config.NUMERIC_FEATURES].median()
    mode = st.radio("Input method", ["Form", "CSV upload"], horizontal=True)
    if mode == "Form":
        with st.form("score_form"):
            s1, s2 = st.columns(2)
            station = s1.selectbox("📍 Station", bundle["known_stations"] + ["(other / unseen station)"])
            today = s2.date_input("📅 Today's date", value=dt.date(2017, 1, 10))
            st.markdown("**Today's measurements** (defaults = dataset medians; type anything, "
                        "invalid values are flagged)")
            labels = {"energy_kwh": "Energy today (kWh/m²)", "energy_lag1": "Energy yesterday",
                      "energy_lag2": "Energy 2 days ago", "energy_roll7": "7-day mean energy",
                      "peak_ghi": "Peak GHI today (W/m²)", "diffuse_fraction": "Diffuse fraction (0-1)",
                      "midday_ghi_cv": "Midday variability (CV)", "temp_mean": "Mean temperature (°C)",
                      "temp_range": "Temperature range (°C)", "rh_mean": "Mean humidity (%)",
                      "rh_max": "Max humidity (%)", "wind_mean": "Mean wind (m/s)",
                      "gust_max": "Max gust (m/s)", "pressure_mean": "Mean pressure (hPa)",
                      "pressure_change_1d": "Pressure change vs yesterday (hPa)",
                      "valid_slots": "Valid readings today (0-144)"}
            values, cols = {}, st.columns(4)
            for i, (feat, label) in enumerate(labels.items()):
                values[feat] = cols[i % 4].number_input(label, value=float(round(med[feat], 2)))
            cleaned_today = st.checkbox("Sensors were cleaned today")
            unknown = st.multiselect("Treat these fields as missing / unknown", list(labels.keys()))
            submitted = st.form_submit_button("🔮 Predict tomorrow")
        if submitted:
            target = pd.Timestamp(today) + pd.Timedelta(days=1)
            doy = target.dayofyear
            unseen = station.startswith("(other")
            province = ("Unknown" if unseen else
                        features.loc[features["station_name"] == station, "province"].iloc[0])
            row = {**values, "station_name": "UNSEEN_STATION" if unseen else station,
                   "province": province, "cleaned_today": int(cleaned_today),
                   "not_cleaned_today": 0, "target_month": target.month,
                   "target_doy_sin": np.sin(2 * np.pi * doy / 365.25),
                   "target_doy_cos": np.cos(2 * np.pi * doy / 365.25),
                   "energy_roll3": np.nanmean([values["energy_kwh"], values["energy_lag1"],
                                               values["energy_lag2"]])}
            for feat in unknown:
                row[feat] = np.nan
            row["energy_change_1d"] = row["energy_kwh"] - row["energy_lag1"]
            cleaned, warns = validate_inputs(pd.DataFrame([row]), bundle["known_stations"])
            for w in warns:
                st.warning(w)
            res = score(bundle, cleaned)
            p = float(res["probability_poor_tomorrow"].iloc[0])
            g1, g2 = st.columns([2, 3])
            with g1:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 44}},
                    title={"text": f"Chance of a poor solar day on {target.date()}"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1F2A37"},
                           "steps": [{"range": [0, bundle["threshold"] * 100], "color": "#CDEFD9"},
                                     {"range": [bundle["threshold"] * 100, 100], "color": "#F9D0D0"}],
                           "threshold": {"line": {"color": RED, "width": 4},
                                         "value": bundle["threshold"] * 100}}))
                show(gauge, height=300)
            with g2:
                decision = res["decision"].iloc[0]
                (st.error if decision.startswith("ALERT") else st.success)(
                    f"### {'🔴' if decision.startswith('ALERT') else '🟢'} {decision}\n"
                    f"Alert threshold {bundle['threshold']:.0%} · station {station} · for {target.date()}")
                st.markdown("- " + "\n- ".join(CAVEATS[1:3]))
    else:
        template = features[features["date"] >= pd.Timestamp(config.TEST_START)].head(5)
        st.download_button("⬇️ Download a template CSV",
                           template[config.FEATURE_COLUMNS].to_csv(index=False).encode("utf-8"),
                           "scoring_template.csv", "text/csv")
        upload = st.file_uploader("Upload a CSV with the feature columns", type="csv")
        if upload is not None:
            try:
                raw = pd.read_csv(upload)
            except Exception as exc:  # unreadable file -> clear message, no crash
                st.error(f"Could not read the CSV: {exc}")
                raw = None
            if raw is not None and raw.empty:
                st.error("The uploaded CSV has no rows.")
            elif raw is not None:
                cleaned, warns = validate_inputs(raw, bundle["known_stations"])
                for w in warns:
                    st.warning(w)
                out = pd.concat([raw.reset_index(drop=True),
                                 score(bundle, cleaned).reset_index(drop=True)], axis=1)
                st.dataframe(out, hide_index=True)
                st.download_button("⬇️ Download scored CSV", out.to_csv(index=False).encode("utf-8"),
                                   "scored.csv", "text/csv")
