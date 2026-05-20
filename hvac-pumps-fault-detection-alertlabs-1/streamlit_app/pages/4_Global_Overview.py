"""
Global Overview — system status at a point in time.
Uses the loaded dataset: set an "as of" date and see how the ML model
predicts each core (normal vs Failing). Focus is on early failure prediction.
"""
from pathlib import Path
import sys
import html as html_module
from datetime import date as dt_date, time as dt_time
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px

st.set_page_config(page_title="System Overview", layout="wide")


def _go_begin_dashboard_batch() -> None:
    """Hide Streamlit blocks after this point until _go_end_dashboard_batch (one paint for the dashboard)."""
    st.markdown(
        '<span id="go-suspend-start" style="display:none" aria-hidden="true"></span>',
        unsafe_allow_html=True,
    )
    components.html(
        """<script>
(function () {
  var w = window.parent;
  var d = w.document;
  w.__goOverviewReveal = function () {
    if (w.__goOverviewObserver) {
      w.__goOverviewObserver.disconnect();
      w.__goOverviewObserver = null;
    }
    if (w.__goOverviewTid) {
      clearTimeout(w.__goOverviewTid);
      w.__goOverviewTid = null;
    }
    (w.__goOverviewHidden || []).forEach(function (el) {
      try {
        el.style.visibility = "";
      } catch (e) {}
    });
    w.__goOverviewHidden = [];
  };
  var start = d.getElementById("go-suspend-start");
  if (!start) return;
  var ec = start.closest('[data-testid="element-container"]');
  if (!ec || !ec.parentElement) return;
  var parent = ec.parentElement;
  var hidden = [];
  w.__goOverviewHidden = hidden;
  function hideSiblingsAfterMarker() {
    var n = ec.nextElementSibling;
    while (n) {
      if (hidden.indexOf(n) === -1) {
        n.style.visibility = "hidden";
        hidden.push(n);
      }
      n = n.nextElementSibling;
    }
  }
  hideSiblingsAfterMarker();
  var obs = new MutationObserver(function () {
    hideSiblingsAfterMarker();
  });
  obs.observe(parent, { childList: true });
  w.__goOverviewObserver = obs;
  w.__goOverviewTid = w.setTimeout(w.__goOverviewReveal, 8000);
})();
</script>""",
        height=0,
        width=0,
    )


def _go_end_dashboard_batch() -> None:
    components.html(
        """<script>
try {
  if (window.parent.__goOverviewReveal) window.parent.__goOverviewReveal();
} catch (e) {}
</script>""",
        height=0,
        width=0,
    )

_streamlit_app_root = Path(__file__).resolve().parents[1]
if str(_streamlit_app_root) not in sys.path:
    sys.path.insert(0, str(_streamlit_app_root))

from layouts.sidebar import setup_layout
from modules.inject_css import inject_css
from lib import (
    DEFAULT_ARTIFACTS,
    ModelArtifacts,
    load_all_artifacts,
    ensure_timestamp,
    preprocess_hvac_mode,
    load_dataframe,
)
from modules.model_utils import (
    apply_per_core_scaling,
    align_to_model_features,
    add_iforest_score,
    add_lstm_ae_score,
    rf_binary_predict_proba,
)
from modules.data_utils import load_core_ids
from modules.inference import load_lstm_artifacts_with_progress, load_artifacts_for_model

setup_layout()
# Critical layout/title styles first — avoids a brief unstyled flash before styles.css is injected
st.markdown(
    """
    <style>
    .block-container { padding-top: 92px !important; }
    .al-header {
      position: fixed; top: 0; left: 0; width: 100%; height: 64px;
      background: linear-gradient(120deg, #E56D00 0%, #FF7A00 40%, #FF9F4D 100%);
      color: #fff; display: flex; align-items: center; padding: 0 24px;
      z-index: 9999; box-shadow: 0 2px 10px rgba(0,0,0,0.10);
    }
    .al-header-title {
      position: relative; z-index: 1; font-size: 20px; font-weight: 700;
      letter-spacing: 0.2px; white-space: nowrap; margin-left: 2rem;
    }
    .al-config-title {
      color: #E56D00 !important; font-size: 2.25rem !important; font-weight: 700 !important;
      margin-top: -2rem !important; margin-bottom: 0.5rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
inject_css()

st.markdown(
    """
    <div class="al-header">
        <div class="al-header-title">HVAC Fault Detection &amp; Diagnosis</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div id="al-global-overview-page" style="display:none;position:absolute;"></div>', unsafe_allow_html=True)

# ---- Data: use same session data as Fleet / Core Dashboard ----
data_path = st.session_state.get("data_path", "data/final_df_2.parquet")
df_session = st.session_state.get("dataframe")
if df_session is not None and "core_id" in df_session.columns:
    core_ids = sorted(df_session["core_id"].astype(str).unique().tolist())
    df_full = ensure_timestamp(df_session.copy())
else:
    core_ids = load_core_ids(data_path) or []
    df_full = load_dataframe(None, data_path)
    if df_full is not None:
        df_full = ensure_timestamp(df_full)
        core_ids = sorted(df_full["core_id"].astype(str).unique().tolist())

if not core_ids or df_full is None or df_full.empty:
    st.info("Load data in **Configuration** to see system status. This page runs the ML model on your dataset at a chosen point in time.")
    st.stop()

# Timestamp range for "as of" picker
ts_col = "timestamp"
if ts_col not in df_full.columns:
    st.warning("Dataset has no timestamp column. Add a timestamp column to use the as-of date.")
    st.stop()
df_full[ts_col] = pd.to_datetime(df_full[ts_col], errors="coerce")
df_full = df_full.dropna(subset=[ts_col])
if df_full.empty:
    st.warning("No valid timestamps in the dataset.")
    st.stop()
min_ts = df_full[ts_col].min()
max_ts = df_full[ts_col].max()
min_date = min_ts.date() if hasattr(min_ts, "date") else pd.Timestamp(min_ts).date()
max_date = max_ts.date() if hasattr(max_ts, "date") else pd.Timestamp(max_ts).date()
config = st.session_state.get("artifacts_config", {})

# Default: Aug 10 at 1:00 PM (clamped to data range)
DEFAULT_REPORT_DATE = pd.Timestamp("2025-06-26").date()
DEFAULT_REPORT_TIME = dt_time(12, 0, 0)

def _default_date():
    if min_date <= DEFAULT_REPORT_DATE <= max_date:
        return DEFAULT_REPORT_DATE
    return min(max_date, pd.Timestamp("today").date())

def _format_title_datetime(d: dt_date | pd.Timestamp | None, t) -> str:
    """Format for title: 'Aug 10, 2025, 1:00 PM'."""
    if d is None:
        return "—"
    date_str = pd.Timestamp(d).strftime("%b %d, %Y")
    if t is None:
        return date_str
    h = t.hour % 12 or 12
    am_pm = "AM" if t.hour < 12 else "PM"
    time_str = f"{h}:{t.minute:02d} {am_pm}"
    return f"{date_str}, {time_str}"

# ---- Title row: System Overview + date/time in title (left), Settings (right) ----
BINARY_MODELS = [
    "Baseline Random Forest (Binary)",
    "Isolation Forest + Random Forest (Binary)",
    "LSTM Autoencoder + Random Forest (Binary)",
]
tit_col1, tit_col2 = st.columns([8, 1], width="stretch")
with tit_col1:
    go_title_slot = st.empty()

def _go_render_title() -> None:
    """Fill title from session (call again after inference in the same run — no st.rerun())."""
    la = st.session_state.get("go_last_as_of")
    lt = st.session_state.get("go_last_time")
    if la is not None:
        suffix = _format_title_datetime(la, lt)
        go_title_slot.markdown(
            f'<h1 class="al-config-title">System Overview — {suffix}</h1>',
            unsafe_allow_html=True,
        )
    else:
        go_title_slot.markdown(
            '<h1 class="al-config-title">System Overview — Set date, time, and model in Settings, then Run</h1>',
            unsafe_allow_html=True,
        )


# Preload Settings with last run's values when available
_go_last_as_of = st.session_state.get("go_last_as_of")
_go_last_time = st.session_state.get("go_last_time")
_go_last_model = st.session_state.get("go_last_model")
_default_date_val = _go_last_as_of if _go_last_as_of is not None else _default_date()
_default_time_val = _go_last_time if _go_last_time is not None else DEFAULT_REPORT_TIME
_default_model = _go_last_model if (_go_last_model and _go_last_model in BINARY_MODELS) else BINARY_MODELS[1]
_default_threshold = float(config.get("threshold_lstm", 0.22) if "LSTM" in _default_model else config.get("threshold_if", 0.55))
st.session_state.setdefault("go_settings_model", _default_model)
st.session_state.setdefault("go_settings_date", _default_date_val)
st.session_state.setdefault("go_settings_time", _default_time_val)
st.session_state.setdefault("go_settings_threshold", _default_threshold)

def _go_settings_popover():
    # Form: changing widgets does not rerun the app (no flash). Run applies on submit in the same script run.
    st.caption("Adjust settings, then **Run** to refresh the overview.")
    _committed_model = st.session_state["go_settings_model"]
    _idx = BINARY_MODELS.index(_committed_model) if _committed_model in BINARY_MODELS else 1
    _thr_help = (
        "LSTM + RF: typically 0.22 (22%). IF + RF: typically 0.55 (55%). Baseline RF: typically 0.5 (50%). "
        "Use decimal, e.g. 0.7 = 70%. Predictions above this value are labelled Predicted failure."
    )
    with st.form("go_settings_form", clear_on_submit=False):
        st.selectbox("Model", BINARY_MODELS, index=_idx, key="go_form_model")
        _thr_fallback = float(
            config.get(
                "threshold_lstm" if "LSTM" in _committed_model else "threshold_if",
                0.22 if "LSTM" in _committed_model else 0.55,
            )
        )
        st.number_input(
            "Alert threshold",
            min_value=0.05,
            max_value=0.99,
            value=float(st.session_state.get("go_settings_threshold", _thr_fallback)),
            step=0.01,
            key="go_form_threshold",
            help=_thr_help,
        )
        st.caption("**Date & time**")
        st.date_input(
            "Date",
            value=st.session_state.get("go_settings_date", _default_date_val),
            min_value=min_date,
            max_value=max_date,
            key="go_form_date",
        )
        st.time_input(
            "Time",
            value=st.session_state.get("go_settings_time", _default_time_val),
            key="go_form_time",
        )
        submitted = st.form_submit_button("Run", type="primary", width="stretch")
    if submitted:
        st.session_state["go_settings_model"] = st.session_state["go_form_model"]
        st.session_state["go_settings_threshold"] = float(st.session_state["go_form_threshold"])
        st.session_state["go_settings_date"] = st.session_state["go_form_date"]
        st.session_state["go_settings_time"] = st.session_state["go_form_time"]
        st.session_state["_go_run_requested"] = True

with tit_col2:
    with st.popover("Settings", help="Date, time, model, and threshold", width="stretch"):
        _go_settings_popover()

_go_render_title()

model_choice = st.session_state.get("go_settings_model", _default_model)
as_of_date = st.session_state.get("go_settings_date", _default_date_val)
as_of_time = st.session_state.get("go_settings_time", _default_time_val)
threshold = st.session_state.get("go_settings_threshold", _default_threshold)
as_of_end = pd.Timestamp.combine(as_of_date, as_of_time)
st.space("xsmall")
# Normalize timestamps for comparison (avoid tz-aware vs naive issues)
def _ts_naive(series: pd.Series) -> pd.Series:
    """Return series as timezone-naive for comparison with as_of_end."""
    s = pd.to_datetime(series, errors="coerce")
    if hasattr(s.dtype, "tz") and s.dtype.tz is not None:
        return s.dt.tz_localize(None)
    return s

# ---- Artifacts ----
art_dir = st.session_state.get("artifacts_dir", "artifacts") or "artifacts"
artifacts = ModelArtifacts(
    rf_baseline_path=config.get("rf_baseline_path", DEFAULT_ARTIFACTS.rf_baseline_path),
    rf_baseline_feats_path=config.get("rf_baseline_feats_path", DEFAULT_ARTIFACTS.rf_baseline_feats_path),
    rf_baseline_scalers_path=config.get("rf_baseline_scalers_path", DEFAULT_ARTIFACTS.rf_baseline_scalers_path),
    rf_if_path=config.get("rf_if_path", DEFAULT_ARTIFACTS.rf_if_path),
    iforest_models_path=config.get("iforest_models_path", DEFAULT_ARTIFACTS.iforest_models_path),
    rf_if_feats_path=config.get("rf_if_feats_path", DEFAULT_ARTIFACTS.rf_if_feats_path),
    rf_if_scalers_path=config.get("rf_if_scalers_path", DEFAULT_ARTIFACTS.rf_if_scalers_path),
    rf_lstm_path=config.get("rf_lstm_path", DEFAULT_ARTIFACTS.rf_lstm_path),
    lstm_models_path=config.get("lstm_models_path", DEFAULT_ARTIFACTS.lstm_models_path),
    rf_lstm_feats_path=config.get("rf_lstm_feats_path", DEFAULT_ARTIFACTS.rf_lstm_feats_path),
    rf_lstm_scalers_path=config.get("rf_lstm_scalers_path", DEFAULT_ARTIFACTS.rf_lstm_scalers_path),
    seq_len=int(config.get("seq_len", DEFAULT_ARTIFACTS.seq_len)),
    rf_3_path=config.get("rf_3_path", DEFAULT_ARTIFACTS.rf_3_path),
    iforest_3_path=config.get("iforest_3_path", DEFAULT_ARTIFACTS.iforest_3_path),
    feats_3_path=config.get("feats_3_path", DEFAULT_ARTIFACTS.feats_3_path),
    scalers_3_path=config.get("scalers_3_path", DEFAULT_ARTIFACTS.scalers_3_path),
)

# Last N points for trend / summary stats (configurable in Settings later if desired)
LAST_N = 10
TREND_SLOPE_THRESHOLD = 0.01

# Map to internal model key used by load_artifacts_for_model
MODEL_TO_KEY = {
    "Baseline Random Forest (Binary)": "Baseline RF (binary)",
    "Isolation Forest + Random Forest (Binary)": "IF + RF Hybrid (binary)",
    "LSTM Autoencoder + Random Forest (Binary)": "LSTM-AE + RF Hybrid (binary)",
}
model_key = MODEL_TO_KEY.get(model_choice, model_choice)


def _trend_from_slope(probs: np.ndarray) -> str:
    """Return Rising / Stable / Falling from slope of last LAST_N probs."""
    if len(probs) < 2:
        return "Stable"
    n = min(LAST_N, len(probs))
    x = np.arange(n, dtype=float)
    y = np.asarray(probs[-n:], dtype=float)
    if np.isnan(y).any() or y.std() < 1e-9:
        return "Stable"
    slope = np.polyfit(x, y, 1)[0]
    if slope > TREND_SLOPE_THRESHOLD:
        return "Rising"
    if slope < -TREND_SLOPE_THRESHOLD:
        return "Falling"
    return "Stable"


def _format_last_alert(ts: pd.Timestamp | None, as_of_end: pd.Timestamp) -> str:
    """Format last alert as relative time (e.g. '2 h ago') or absolute, or '—'."""
    if ts is None or pd.isna(ts):
        return "—"
    delta = as_of_end - pd.Timestamp(ts)
    total_sec = delta.total_seconds()
    if total_sec < 60:
        return "Just now"
    if total_sec < 3600:
        return f"{int(total_sec / 60)} min ago"
    if total_sec < 86400:
        return f"{int(total_sec / 3600)} h ago"
    if total_sec < 86400 * 7:
        return f"{int(total_sec / 86400)} d ago"
    return ts.strftime("%Y-%m-%d %H:%M")


def eval_core_at_time(
    cid: str,
    sub_model: pd.DataFrame,
    artifacts_loaded: dict,
    as_of_end_ts: pd.Timestamp,
) -> dict | None:
    """Run the selected binary model on one core's data (up to as_of). Return dict with label, probability, last_alert_ts, last-N stats, trend."""
    if sub_model is None or sub_model.empty:
        return None
    sub_model = sub_model.sort_values(ts_col).reset_index(drop=True)
    if sub_model.empty:
        return None

    if model_choice == "Baseline Random Forest (Binary)":
        rf = artifacts_loaded.get("rf_baseline")
        feats = artifacts_loaded.get("baseline_feats")
        scalers = artifacts_loaded.get("baseline_scalers")
        if rf is None or feats is None:
            return None
        base = [c for c in feats if c in sub_model.columns]
        df_scaled = apply_per_core_scaling(sub_model, base, cid, scalers)
        X = align_to_model_features(rf, df_scaled, fallback_cols=feats)
        prob = rf_binary_predict_proba(rf, X)
        pred = (prob > threshold).astype(int)

    elif model_choice == "Isolation Forest + Random Forest (Binary)":
        rf = artifacts_loaded.get("rf_if")
        feats = artifacts_loaded.get("if_feats")
        scalers = artifacts_loaded.get("if_scalers")
        iforest_models = artifacts_loaded.get("iforest_models")
        if rf is None or feats is None:
            return None
        base = [c for c in feats if c != "iforest_score" and c in sub_model.columns]
        df_scaled = apply_per_core_scaling(sub_model, base, cid, scalers)
        df_h = add_iforest_score(df_scaled, base, iforest_models)
        X = align_to_model_features(rf, df_h, fallback_cols=feats)
        prob = rf_binary_predict_proba(rf, X)
        pred = (prob > threshold).astype(int)

    elif model_choice == "LSTM Autoencoder + Random Forest (Binary)":
        rf = artifacts_loaded.get("rf_lstm")
        feats = artifacts_loaded.get("lstm_feats")
        scalers = artifacts_loaded.get("lstm_scalers")
        ae_models = artifacts_loaded.get("ae_models")
        if rf is None or feats is None:
            return None
        base = [c for c in feats if c != "lstm_ae_score" and c in sub_model.columns]
        df_scaled = apply_per_core_scaling(sub_model, base, cid, scalers)
        df_h = add_lstm_ae_score(df_scaled, base, ae_models, artifacts.seq_len)
        X = align_to_model_features(rf, df_h, fallback_cols=feats)
        prob = rf_binary_predict_proba(rf, X)
        pred = (prob > threshold).astype(int)
    else:
        return None

    pred_arr = np.asarray(pred)
    prob_arr = np.asarray(prob)
    last_prob = float(prob_arr[-1])

    # Last N summary and trend
    n = min(LAST_N, len(prob_arr))
    probs_last_n = prob_arr[-n:]
    alert_count_last_n = int((pred_arr[-n:] == 1).sum())
    mean_prob_last_n = float(np.mean(probs_last_n)) if n else 0.0
    trend = _trend_from_slope(prob_arr)

    # Label: Failing if either probability or avg probability (last N) exceeds threshold
    label = "Failing" if (last_prob > threshold or mean_prob_last_n > threshold) else "Normal"

    # Last alert time: last index where pred == 1
    last_alert_idx = np.where(pred_arr == 1)[0]
    last_alert_ts = None
    if len(last_alert_idx) > 0:
        idx = int(last_alert_idx[-1])
        last_alert_ts = pd.Timestamp(sub_model[ts_col].iloc[idx])

    return {
        "label": label,
        "probability": last_prob,
        "last_alert_ts": last_alert_ts,
        "alert_count_last_n": alert_count_last_n,
        "mean_prob_last_n": mean_prob_last_n,
        "trend": trend,
    }


# ---- Run inference when user clicks Run ----
# Only include cores that have at least one row ON the chosen date (timestamp date == as_of_date)
# So if the chosen date is 2025-04-14, a core must have data on 2025-04-14 to appear at all
_ts = _ts_naive(df_full[ts_col])
_ts_date = _ts.dt.date
core_ids_in_period = [
    cid for cid in core_ids
    if ((df_full["core_id"].astype(str) == str(cid)) & (_ts_date == as_of_date)).any()
]

# On first open (no cached results), run once so the page shows a value right away
auto_run = st.session_state.get("go_results_df") is None and len(core_ids_in_period) > 0
run_clicked = st.session_state.pop("_go_run_requested", False) or auto_run

results_df = None
if run_clicked or auto_run:
    progress_placeholder = st.empty()
    with progress_placeholder.container():
        progress = st.progress(0, text="Loading model...")
    if "LSTM" in model_choice:
        artifacts_loaded = load_lstm_artifacts_with_progress(art_dir, config, lambda p, msg: progress.progress(p, text=msg))
    else:
        artifacts_loaded = load_artifacts_for_model(art_dir, config, model_key)
    progress.progress(0.2, text="Running inference per core...")
    df_up_to = df_full[_ts <= as_of_end].copy()
    df_preprocessed = preprocess_hvac_mode(df_up_to)
    rows = []
    n = len(core_ids_in_period)
    status_placeholder = st.empty()
    for i, cid in enumerate(core_ids_in_period):
        status_placeholder.caption(f"Core {i+1}/{n}: {cid}")
        sub_model = df_preprocessed[df_preprocessed["core_id"].astype(str) == str(cid)]
        if sub_model.empty:
            continue
        out = eval_core_at_time(str(cid), sub_model, artifacts_loaded, as_of_end)
        if out is None:
            rows.append({
                "core_id": cid,
                "prediction": "—",
                "probability": None,
                "last_alert_ts": None,
                "last_alert_str": "—",
                "alert_count_last_n": 0,
                "mean_prob_last_n": None,
                "trend": "—",
            })
        else:
            last_alert_str = _format_last_alert(out["last_alert_ts"], as_of_end)
            rows.append({
                "core_id": cid,
                "prediction": out["label"],
                "probability": out["probability"],
                "last_alert_ts": out["last_alert_ts"],
                "last_alert_str": last_alert_str,
                "alert_count_last_n": out["alert_count_last_n"],
                "mean_prob_last_n": out["mean_prob_last_n"],
                "trend": out["trend"],
            })
        if n:
            progress.progress(0.2 + 0.8 * (i + 1) / n)
    progress_placeholder.empty()
    status_placeholder.empty()
    results_df = pd.DataFrame(rows)
    go_top_predictors = []
    if model_choice == "Baseline Random Forest (Binary)":
        rf = artifacts_loaded.get("rf_baseline")
        feats = artifacts_loaded.get("baseline_feats")
    elif model_choice == "Isolation Forest + Random Forest (Binary)":
        rf = artifacts_loaded.get("rf_if")
        feats = artifacts_loaded.get("if_feats")
    elif model_choice == "LSTM Autoencoder + Random Forest (Binary)":
        rf = artifacts_loaded.get("rf_lstm")
        feats = artifacts_loaded.get("lstm_feats")
    else:
        rf = None
        feats = None
    if rf is not None and hasattr(rf, "feature_importances_"):
        names = getattr(rf, "feature_names_in_", None)
        if names is None and feats is not None:
            names = list(feats) if hasattr(feats, "__iter__") and not isinstance(feats, str) else [feats]
        imp = rf.feature_importances_
        if names is not None and len(names) == len(imp):
            order = np.argsort(imp)[::-1]
            go_top_predictors = [(str(names[j]), float(imp[j])) for j in order[:7]]
        elif len(imp) > 0:
            go_top_predictors = [(f"Feature {i}", float(imp[i])) for i in np.argsort(imp)[::-1][:7]]
    st.session_state["go_top_predictors"] = go_top_predictors
    prev_df = st.session_state.get("go_results_df")
    if prev_df is not None and not prev_df.empty:
        st.session_state["go_prev_total"] = len(prev_df)
        st.session_state["go_prev_normal"] = (prev_df["prediction"] == "Normal").sum()
        st.session_state["go_prev_fail"] = (prev_df["prediction"] == "Failing").sum()
    st.session_state["go_results_df"] = results_df
    st.session_state["go_last_as_of"] = as_of_date
    st.session_state["go_last_time"] = as_of_time
    st.session_state["go_last_model"] = model_choice
    _go_render_title()

# Show last results (or prompt to run) — use keys that don't conflict with widget keys
results_df = st.session_state.get("go_results_df")
last_as_of = st.session_state.get("go_last_as_of")
last_time = st.session_state.get("go_last_time")
last_model = st.session_state.get("go_last_model")

if results_df is None or results_df.empty:
    st.info("Choose an **as of date** and **model** in the sidebar, then click **Run** to see how the ML model predicts each core at that point in time.")
    st.stop()

# Only show cores that had data ON the reporting date (same day as last_as_of)
# So cores with no data on that date are fully excluded (no card, not in pie)
_ts_report = _ts_naive(df_full[ts_col])
_ts_report_date = _ts_report.dt.date
cores_valid_for_report = [
    cid for cid in core_ids
    if ((df_full["core_id"].astype(str) == str(cid)) & (_ts_report_date == last_as_of)).any()
]
results_df = results_df[results_df["core_id"].astype(str).isin(cores_valid_for_report)].copy()
if results_df.empty:
    st.info("No cores had data on the reporting date. Choose a different date in Settings and **Run**.")
    st.stop()

# If user changed date/time/model but didn't click Run, show last results with a note
if (last_as_of != as_of_date or last_time != as_of_time or last_model != model_choice) and last_as_of is not None:
    t_str = last_time.strftime("%H:%M") if last_time else "23:59"
    st.caption(f"Showing last run (reporting **{last_as_of}** {t_str} with **{last_model}**). Click **Run** in Settings to update.")

# Batch the dashboard DOM updates so the section reveals together (not piecemeal while Streamlit streams).
_go_begin_dashboard_batch()

# ---- System status as of [date] ----
normal_count = (results_df["prediction"] == "Normal").sum()
pred_fail_count = (results_df["prediction"] == "Failing").sum()
total = len(results_df)
skip_count = (results_df["prediction"] == "—").sum()

# Trend vs previous run (stored when user last clicked Run)
prev_total = st.session_state.get("go_prev_total")
prev_normal = st.session_state.get("go_prev_normal")
prev_fail = st.session_state.get("go_prev_fail")
def _trend_str(current, prev, improve_positive: bool):
    if prev is None:
        return "", None
    d = current - prev
    if d == 0:
        return "—", "#64748b"
    if improve_positive:  # more is good (e.g. normal)
        color = "#16a34a" if d > 0 else "#dc2626"
    else:  # less is good (e.g. Failing)
        color = "#16a34a" if d < 0 else "#dc2626"
    sign = "+" if d > 0 else ""
    return f"{sign}{d}", color
delta_total, _ = _trend_str(total, prev_total, True)
delta_normal, color_normal = _trend_str(normal_count, prev_normal, True)
delta_fail, color_fail = _trend_str(pred_fail_count, prev_fail, False)

def _key_predictors_html() -> str:
    """HTML for Key predictors section (feature importance from last run)."""
    top = st.session_state.get("go_top_predictors") or []
    if not top:
        return '<div class="go-key-predictors"><div class="go-key-predictors__title"><span class="material-symbols-outlined" style="font-size:16px;">insights</span>Key predictors</div><p style="margin:0;font-size:12px;color:#94a3b8;">Run analysis to see top model features.</p></div>'
    max_imp = max((p[1] for p in top), default=1.0) or 1.0
    items = "".join(
        f'<span class="go-key-predictors__item">{name}<span>{(imp / max_imp):.0%}</span></span>'
        for name, imp in top
    )
    return (
        '<div class="go-key-predictors">'
        '<div class="go-key-predictors__title"><span class="material-symbols-outlined" style="font-size:16px;">insights</span>Key predictors</div>'
        f'<div class="go-key-predictors__list">{items}</div></div>'
    )
    

# Alerts in past 48h (for panel to the right of pie)
ALERTS_HOURS = 48
_cutoff_48h = as_of_end - pd.Timedelta(hours=ALERTS_HOURS)

def _alert_within_window(ts) -> bool:
    if ts is None or pd.isna(ts):
        return False
    t = pd.Timestamp(ts)
    if getattr(t, "tzinfo", None) is not None and t.tzinfo is not None:
        try:
            t = t.tz_localize(None)
        except Exception:
            t = t.replace(tzinfo=None)
    return t >= _cutoff_48h

has_alert_ts = results_df["last_alert_ts"].apply(_alert_within_window)
alerts_df = results_df[has_alert_ts].copy()
if not alerts_df.empty:
    alerts_df = alerts_df.sort_values(
        by=["last_alert_ts", "mean_prob_last_n", "probability"],
        ascending=[False, False, False],
        na_position="last",
    )

# Compact status overview: metrics | pie | alerts
reporting_dt = f"{last_as_of} {last_time.strftime('%H:%M')}" if last_as_of and last_time else str(last_as_of)
STATUS_CHART_HEIGHT = 280

with st.container(border=False):
    st.markdown(
        """
        <style>
        .go-status-overview-header { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid rgba(0,0,0,0.06); }
        .go-status-kpis { display:grid; grid-template-columns: repeat(3, 1fr); gap:16px; }
        .go-status-kpi { background:#f8fafc; border-radius:14px; padding:18px 16px; border:1px solid rgba(0,0,0,0.06); text-align:center; }
        .go-status-kpi__label { display:flex; align-items:center; justify-content:center; gap:6px; font-size:13px; text-transform:uppercase; letter-spacing:0.04em; color:#64748b; margin-bottom:8px; }
        .go-status-kpi__value { font-size:42px; font-weight:700; color:#0f172a; line-height:1.1; }
        .go-status-kpi__trend { font-size:14px; font-weight:600; margin-top:4px; }
        .go-status-summary { margin-top:14px; font-size:13px; color:#475569; line-height:1.4; }
        .go-key-predictors { margin-top:14px; padding-top:12px; border-top:1px solid rgba(0,0,0,0.06); }
        .go-key-predictors__title { font-size:11px; text-transform:uppercase; letter-spacing:0.04em; color:#64748b; margin-bottom:8px; display:flex; align-items:center; gap:6px; }
        .go-key-predictors__list { display:flex; flex-wrap:wrap; gap:6px 12px; }
        .go-key-predictors__item { background:#f1f5f9; border-radius:8px; padding:4px 10px; font-size:12px; color:#334155; }
        .go-key-predictors__item span { color:#64748b; font-size:11px; margin-left:4px; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    col_pie, col_metrics, col_alerts = st.columns([0.5, 1, 1])
    with col_pie:
        with st.container(border=True, gap="small", height="stretch"):
            counts = results_df[results_df["prediction"] != "—"]["prediction"].value_counts()
            if not counts.empty:
                fig = px.pie(
                    values=counts.values,
                    names=counts.index,
                    color=counts.index,
                    color_discrete_map={
                        "Normal": "#34D399",
                        "Failing": "#ef4444"
                    },
                    hole=0.5,
                )

                fig.update_layout(
                    height=STATUS_CHART_HEIGHT,
                    autosize=True,
                    margin=dict(t=0, b=0, l=0, r=0),
                    showlegend=True,
                    legend=dict(
                        orientation="h",
                        x=0.5,
                        xanchor="center",
                        y=-0.01,
                        yanchor="top",
                        bgcolor="rgba(0,0,0,0)",
                        borderwidth=0,
                        itemsizing="constant",
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12),
                )

                fig.update_traces(
                    domain=dict(x=[0.0, 1.0], y=[0.02, 1.0]),
                    textposition="inside",
                    textinfo="percent+label",
                    insidetextfont=dict(size=11),
                )

                st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown(
                    f'<div style="height:{STATUS_CHART_HEIGHT}px; display:flex; align-items:center; justify-content:center; background:#f8fafc; border-radius:12px; color:#64748b; font-size:14px;">No predictions to display</div>',
                    unsafe_allow_html=True,
                )
    with col_metrics:
        with st.container(border=True, gap="small", height="stretch"):
            def _trend_html(delta, hex_color, default_hex="#64748b"):
                if prev_total is None and not delta: return '<span class="go-status-kpi__trend" style="color:#94a3b8;">—</span>'
                c = hex_color or default_hex
                return f'<span class="go-status-kpi__trend" style="color:{c};">vs last run: {delta or "—"}</span>'
            trend_total = _trend_html(delta_total, None)
            trend_normal = _trend_html(delta_normal, color_normal, "#34D399")
            trend_fail = _trend_html(delta_fail, color_fail, "#ef4444")
            st.markdown(
                f'<div class="go-status-kpis">'
                f'<div class="go-status-kpi">'
                f'<div class="go-status-kpi__label"><span class="material-symbols-outlined" style="font-size:20px;">precision_manufacturing</span>Total</div>'
                f'<div class="go-status-kpi__value">{total}</div>{trend_total}'
                f'</div>'
                f'<div class="go-status-kpi">'
                f'<div class="go-status-kpi__label"><span class="material-symbols-outlined" style="font-size:20px;color:#34D399;">check_circle</span>Normal</div>'
                f'<div class="go-status-kpi__value">{normal_count}</div>{trend_normal}'
                f'</div>'
                f'<div class="go-status-kpi">'
                f'<div class="go-status-kpi__label"><span class="material-symbols-outlined" style="font-size:20px;color:#ef4444;">warning</span>Failing</div>'
                f'<div class="go-status-kpi__value">{pred_fail_count}</div>{trend_fail}'
                f'</div>'
                f'</div>'
                f'<div class="go-status-summary">'
                + (f' · <strong>{skip_count}</strong> no prediction' if skip_count else '') + '</div>'
                + _key_predictors_html(),
                unsafe_allow_html=True,
            )
            st.space("xsmall")
            if skip_count > 0:
                st.caption("Some cores had no prediction (e.g. insufficient window).")
    with col_alerts:
        with st.container(border=True, gap="small", height="stretch"):
            st.markdown(
                '<div style="margin-top:0; display:flex; align-items:center; justify-content:center; gap:6px; font-size:1.5rem;">'
                '<span class="material-symbols-outlined" style="font-size:20px;color:#ef4444;">warning</span>'
                '<strong>Alerts (Past 48h)</strong>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.space("small")
            st.space("xsmall")
            if alerts_df.empty:
                st.caption("No alerts in the past 48 hours.")
            else:
                st.markdown(
                    "<style>"
                    ".alerts-tbl-wrap { width:100%; overflow:hidden; border-radius:10px; border:1px solid rgba(0,0,0,0.08); box-shadow:0 1px 3px rgba(0,0,0,0.06); background:#fff; }"
                    ".alerts-tbl { width:100%; border-collapse:collapse; font-size:13px; table-layout:fixed; }"
                    ".alerts-tbl th:nth-child(1), .alerts-tbl td:nth-child(1) { width:36%; }"
                    ".alerts-tbl th:nth-child(2), .alerts-tbl td:nth-child(2) { width:14%; }"
                    ".alerts-tbl th:nth-child(3), .alerts-tbl td:nth-child(3) { width:14%; }"
                    ".alerts-tbl th:nth-child(4), .alerts-tbl td:nth-child(4) { width:18%; }"
                    ".alerts-tbl th:nth-child(5), .alerts-tbl td:nth-child(5) { width:18%; }"
                    ".alerts-tbl th { text-align:left; padding:10px 12px; font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:#64748b; background:#f8fafc; border-bottom:1px solid #e2e8f0; }"
                    ".alerts-tbl td { padding:10px 12px; border-bottom:1px solid #f1f5f9; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }"
                    ".alerts-tbl tbody tr:last-child td { border-bottom:none; }"
                    ".alerts-tbl tbody tr:hover { background:#fafafa; }"
                    ".alerts-tbl .alerts-tbl-core { font-weight:700; color:#0f172a; }"
                    ".alerts-tbl .alerts-tbl-num { font-variant-numeric:tabular-nums; color:#334155; }"
                    ".alerts-tbl .alerts-tbl-when { color:#64748b; font-size:12px; }"
                    ".alerts-tbl .alerts-tbl-status { font-size:12px; font-weight:600; }"
                    ".alerts-tbl .alerts-tbl-status--fail { color:#dc2626; background:#fef2f2; padding:3px 8px; border-radius:6px; display:inline-block; }"
                    ".alerts-tbl .alerts-tbl-status--ok { color:#16a34a; background:#f0fdf4; padding:3px 8px; border-radius:6px; display:inline-block; }"
                    ".alerts-tbl tbody tr:nth-child(even) { background:#fafbfc; }"
                    ".alerts-tbl tbody tr:nth-child(even):hover { background:#f1f5f9; }"
                    "</style>",
                    unsafe_allow_html=True,
                )
                rows = []
                for _, row in alerts_df.iterrows():
                    cid = row["core_id"]
                    prob = row.get("probability")
                    mean_n = row.get("mean_prob_last_n")
                    last_alert_str = str(row.get("last_alert_str", "—"))
                    pred = row.get("prediction", "—")
                    prob_str = f"{prob:.1%}" if prob is not None and pd.notna(prob) else "—"
                    mean_str = f"{mean_n:.1%}" if mean_n is not None and pd.notna(mean_n) else "—"
                    status_class = "alerts-tbl-status--fail" if pred == "Failing" else "alerts-tbl-status--ok"
                    status_html = f'<span class="alerts-tbl-status {status_class}">{html_module.escape(str(pred))}</span>'
                    rows.append(
                        f"<tr>"
                        f'<td class="alerts-tbl-core" title="{html_module.escape(str(cid))}">{html_module.escape(str(cid))}</td>'
                        f'<td class="alerts-tbl-num" title="{html_module.escape(prob_str)}">{html_module.escape(prob_str)}</td>'
                        f'<td class="alerts-tbl-num" title="{html_module.escape(mean_str)}">{html_module.escape(mean_str)}</td>'
                        f'<td class="alerts-tbl-when" title="{html_module.escape(last_alert_str)}">{html_module.escape(last_alert_str)}</td>'
                        f'<td>{status_html}</td>'
                        f"</tr>"
                    )
                table_html = (
                    '<div class="alerts-tbl-wrap">'
                    '<table class="alerts-tbl">'
                    "<thead><tr><th>Core</th><th>Prob %</th><th>Avg %</th><th>When</th><th>Status</th></tr></thead>"
                    "<tbody>" + "".join(rows) + "</tbody></table></div>"
                )
                st.markdown(table_html, unsafe_allow_html=True)
                st.space("small")
# ---- All cores: hockey-card grid (card CSS lives in assets/styles.css with main inject — avoids FOUC) ----
st.space("medium")
with st.container(border=True, gap="small"):
    st.markdown(
        '<h2 style="margin-top:0; display:flex; align-items:center; gap:8px;">'
        'Active Cores</h2>',
        unsafe_allow_html=True,
    )
    st.space("xsmall")
    _data_src = "session (Configuration)" if st.session_state.get("dataframe") is not None else st.session_state.get("data_path", "data_path")
    display = results_df.copy()
    if "probability" in display.columns:
        display["probability"] = display["probability"].apply(lambda x: f"{x:.1%}" if x is not None and pd.notna(x) else "—")
    if "mean_prob_last_n" in display.columns:
        display["mean_prob_last_n"] = display["mean_prob_last_n"].apply(lambda x: f"{x:.1%}" if x is not None and pd.notna(x) else "—")
    # Ensure new columns exist for old session state (from before last_alert/trend was added)
    for col, default in [("last_alert_str", "—"), ("alert_count_last_n", 0), ("mean_prob_last_n", "—"), ("trend", "—")]:
        if col not in display.columns:
            display[col] = default

    CARDS_PER_ROW = 4
    for start in range(0, len(display), CARDS_PER_ROW):
        cols = st.columns(CARDS_PER_ROW)
        for j in range(CARDS_PER_ROW):
            idx = start + j
            if idx >= len(display):
                with cols[j]:
                    st.write("")
                continue
            r = display.iloc[idx]
            raw = results_df.iloc[idx]
            prob_val = raw.get("probability")
            mean_val = raw.get("mean_prob_last_n")
            prob_over = prob_val is not None and pd.notna(prob_val) and float(prob_val) > threshold
            mean_over = mean_val is not None and pd.notna(mean_val) and float(mean_val) > threshold
            prob_value_class = "go-card__chip-value go-card__chip-value--over" if prob_over else "go-card__chip-value"
            mean_value_class = "go-card__chip-value go-card__chip-value--over" if mean_over else "go-card__chip-value"
            st.space("xsmall")
            with cols[j]:
                with st.container(border=True): 
                    pred = r["prediction"]
                    if pred == "Normal":
                        card_class = "go-card go-card--normal"
                        badge_class = "go-card__badge go-card__badge--normal"
                    elif pred == "Failing":
                        card_class = "go-card go-card--failure"
                        badge_class = "go-card__badge go-card__badge--failure"
                    else:
                        card_class = "go-card go-card--inactive"
                        badge_class = "go-card__badge go-card__badge--inactive"
                    prob_str = r.get("probability", "—")
                    last_alert = r.get("last_alert_str", "—")
                    trend = r.get("trend", "—")
                    alert_n = r.get("alert_count_last_n", 0)
                    mean_n = r.get("mean_prob_last_n", "—")
                    cid = r["core_id"]
                    _icon = "check_circle" if pred == "Normal" else "warning" if pred == "Failing" else "remove_circle"
                    # One balanced HTML block (no Streamlit widget between open/close divs) — prevents invalid DOM / unstyled flash
                    st.markdown(
                        f'<div class="go-card-unit">'
                        f'<div class="{card_class}">'
                        f'<div class="go-card__header" style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px;">'
                        f'<span class="material-symbols-outlined al-icon-sm">precision_manufacturing</span>'
                        f'<span class="go-card__id">{html_module.escape(str(cid))}</span>'
                        f'<span class="{badge_class}">{html_module.escape(str(pred))}</span>'
                        f'</div>'
                        f'<div class="go-card__metrics" style="display:grid;grid-template-columns:1fr 1fr;gap:8px 12px;margin-top:8px;">'
                        f'<div class="go-card__chip"><div class="go-card__chip-label">Probability</div><div class="{prob_value_class}">{html_module.escape(str(prob_str))}</div></div>'
                        f'<div class="go-card__chip"><div class="go-card__chip-label">Last alert</div><div class="go-card__chip-value">{html_module.escape(str(last_alert))}</div></div>'
                        f'<div class="go-card__chip"><div class="go-card__chip-label">Trend</div><div class="go-card__chip-value">{html_module.escape(str(trend))}</div></div>'
                        f'<div class="go-card__chip"><div class="go-card__chip-label">Alerts (last {LAST_N})</div><div class="go-card__chip-value">{html_module.escape(str(alert_n))}</div></div>'
                        f'<div class="go-card__chip go-card__chip--span2"><div class="go-card__chip-label">Avg prob (last {LAST_N})</div><div class="{mean_value_class}">{html_module.escape(str(mean_n))}</div></div>'
                        f'</div></div></div>',
                        unsafe_allow_html=True,
                    )
                    if st.button("Open single-core view", key=f"go_card_{idx}_{cid}", use_container_width=True):
                        st.session_state["core_dashboard_preselect_core"] = str(cid)
                        st.session_state["auto_run_request"] = True
                        st.switch_page("pages/1_Core_Dashboard.py")

_go_end_dashboard_batch()

# Only offer cores that are in the current results (valid in period)
# results_core_ids = results_df["core_id"].tolist() if results_df is not None and not results_df.empty else []
# st.sidebar.markdown('<span class="material-symbols-outlined al-icon-sm" style="vertical-align:middle;margin-right:4px;">search</span> **Inspect core**', unsafe_allow_html=True)
# selected = st.sidebar.selectbox("Inspect core", options=["— Select —"] + results_core_ids, key="go_core", label_visibility="collapsed")
# if selected and selected != "— Select —":
#     with st.sidebar.expander("Core detail", expanded=True):
#         r = results_df[results_df["core_id"] == selected].iloc[0]
#         st.write("**Prediction:**", r["prediction"])
#         if r.get("probability") is not None and pd.notna(r.get("probability")):
#             p = float(r["probability"])
#             p_str = f'{p:.3f}'
#             if p > threshold:
#                 st.markdown(f"**Probability:** <span style='color:#dc2626;font-weight:700'>{p_str}</span>", unsafe_allow_html=True)
#             else:
#                 st.write("**Probability:**", p_str)
#         mean_p = r.get("mean_prob_last_n")
#         if mean_p is not None and pd.notna(mean_p):
#             mean_p = float(mean_p)
#             mean_str = f"{mean_p:.3f}"
#             if mean_p > threshold:
#                 st.markdown(f"**Avg prob (last {LAST_N}):** <span style='color:#dc2626;font-weight:700'>{mean_str}</span>", unsafe_allow_html=True)
#             else:
#                 st.write(f"**Avg prob (last {LAST_N}):**", mean_str)
#         st.write("**Last alert:**", r.get("last_alert_str", "—"))
#         st.write("**Trend (last {}):**".format(LAST_N), r.get("trend", "—"))
#         st.write("**Alerts in last {}:**".format(LAST_N), r.get("alert_count_last_n", 0))
#         if st.button("Open single-core view", key="go_open_dash"):
#             st.session_state["core_dashboard_preselect_core"] = str(selected)
#             st.switch_page("pages/1_Core_Dashboard.py")
