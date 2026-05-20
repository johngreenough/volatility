# =========================
# UPDATED: Single-Core Page
# =========================
# What this update adds (per your comments):
# 1) A clearly labeled probability/score timeline (separate from label timeline).
# 2) Visible prediction thresholds (as dashed horizontal line on score plots + optional shaded "alert" region).
# 3) Feature-level time series charts (pressure/temperature/etc) with fault overlays so users can validate predictions.
# 4) Model comparison toggle: run multiple models at once + switch/overlay their score curves.
# 5) Charts designed for validation: align features + score + predicted/true labels over the same time axis.

from pathlib import Path
import sys
import os
import warnings
import pandas as pd
import numpy as np
import streamlit as st
import html

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from layouts.sidebar import setup_layout
setup_layout()

warnings.filterwarnings("ignore")
sys.path.append(str(Path(__file__).resolve().parents[1]))

from lib import DEFAULT_ARTIFACTS, preprocess_hvac_mode, ensure_timestamp
from modules.inject_css import inject_css
from modules.data_utils import load_core_ids, load_core_data, create_3label_dataset
from modules.inference import (
    LSTM_LOAD_ERROR_KEY,
    load_artifacts_for_model,
    load_lstm_artifacts_with_progress,
    load_lstm_predictor_artifacts_only,
    run_model_with_timeout,
)
from modules.plot_utils import plot_timeline
from modules.ui_tabs import (
    render_quick_kpis,
    render_quick_kpis_row,
    render_diagnostics_tab,
    render_anomaly_and_sensors_tab,
    render_curves_tab,
    _render_binary_diagnostics_details,
    _render_3label_breakdown
)

st.session_state.setdefault("run_nonce", 0)
st.session_state.setdefault("core_dashboard_view", "dashboard")  # "dashboard" | "compare"

MODEL_LABELS = {
    "Baseline RF (binary)": "Baseline Random Forest (Binary)",
    "IF + RF Hybrid (binary)": "Isolation Forest + Random Forest (Binary)",
    "LSTM-AE + RF Hybrid (binary)": "LSTM Autoencoder + Random Forest (Binary)",
    "IF + RF Hybrid (3-label: 0/2/1)": "Isolation Forest + Random Forest (3-Class)",
}
# Friendly UI labels → internal keys used by inference
MODEL_UI_TO_KEY = {
    "Baseline Random Forest (Binary)": "Baseline RF (binary)",
    "Isolation Forest + Random Forest (Binary)": "IF + RF Hybrid (binary)",
    "LSTM Autoencoder + Random Forest (Binary)": "LSTM-AE + RF Hybrid (binary)",
    "Isolation Forest + Random Forest (3-Class)": "IF + RF Hybrid (3-label: 0/2/1)",
}

# Internal key → friendly UI label
MODEL_KEY_TO_UI = {v: k for k, v in MODEL_UI_TO_KEY.items()}

@st.cache_data(show_spinner=False)
def _load_fault_types() -> pd.DataFrame:
    return pd.read_csv("streamlit_app/data/core_fault_types.csv")

fault_types = _load_fault_types()

def render_context_row(
    *,
    fault_type: str,
    threshold: float,
    rolling: int,
    start_ts,
    end_ts,
):
    fault_cls = (
        "pill-green" if (fault_type or "").strip().lower() == "normal"
        else "pill-orange" if "failed" in (fault_type or "").strip().lower()
        else "pill-grey"
    )
    return f"""
        <div class="al-context-grid">
            <div class="al-context-pill {fault_cls}">
                Fault type: {html.escape(str(fault_type))}
            </div>
            <div class="al-context-pill pill-grey">
                Alerting: Conservative
            </div>
            <div class="al-context-pill pill-grey">
                Threshold: {threshold:.0%}
            </div>
            <div class="al-context-pill pill-grey">
                {start_ts:%b %d} → {end_ts:%b %d}
            </div>
        </div>
    """

MODEL_INTERP = {
    "Baseline RF (binary)": {
        "lines": [
            "Classifies each timestamp as <strong>Normal</strong> or <strong>Fault</strong> using historical sensor patterns.",
            "Look for predicted fault points aligning with known failure periods.",
            "Best used as a simple, interpretable baseline when faults are repeatable.",
        ],
        "icons": ["timeline", "visibility", "check_circle"],
    },
    "IF + RF Hybrid (binary)": {
        "lines": [
            "Uses <strong>Isolation Forest</strong> to score unusual behavior, then a <strong>Random Forest</strong> to classify Normal vs Fault.",
            "Look for score spikes followed by predicted fault points during abnormal operating regimes.",
            "Best when you expect rare faults or “unknown” behavior that isn’t well captured by simple rules.",
        ],
        "icons": ["troubleshoot", "query_stats", "check_circle"],
    },
    "LSTM-AE + RF Hybrid (binary)": {
        "lines": [
            "Uses an <strong>LSTM Autoencoder</strong> to detect sequence deviations, then a <strong>Random Forest</strong> to classify Normal vs Fault.",
            "Look for rising reconstruction/anomaly score before failure periods and fewer, more confident alerts.",
            "Best for gradual or time-dependent failures where lead-up patterns matter.",
        ],
        "icons": ["memory", "show_chart", "check_circle"],
    },
    "IF + RF Hybrid (3-label: 0/2/1)": {
        "lines": [
            "Predicts <strong>Normal</strong>, <strong>Pre-Failure</strong>, or <strong>Failure</strong> at each timestamp using anomaly + classification.",
            "Look for Pre-Failure (Yellow) regions appearing before Failure (Red) to validate early warning behavior.",
            "Best for operational response: investigate during Pre-Failure and intervene before Failure.",
        ],
        "icons": ["rule", "visibility", "check_circle"],
    },
}

def render_model_interpretation_card(model_choice: str) -> None:
    cfg = MODEL_INTERP.get(model_choice)
    if not cfg:
        return

    line1, line2, line3 = cfg["lines"]
    i1, i2, i3 = cfg["icons"]

    st.markdown(
        f"""
        <div class="al-model-card">
          <div class="al-model-title">
            <span class="material-symbols-outlined">psychology</span>
            Model interpretation
          </div>

          <div class="al-model-row">
            <span class="material-symbols-outlined">{html.escape(i1)}</span>
            <div>{line1}</div>
          </div>

          <div class="al-model-row">
            <span class="material-symbols-outlined">{html.escape(i2)}</span>
            <div>{line2}</div>
          </div>

          <div class="al-model-row" style="margin-bottom:0;">
            <span class="material-symbols-outlined">{html.escape(i3)}</span>
            <div>{line3}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_model_interpretation_card_html(model_choice: str) -> str:
    """Return HTML for the model interpretation card (for combined layout)."""
    cfg = MODEL_INTERP.get(model_choice)
    if not cfg:
        return ""
    line1, line2, line3 = cfg["lines"]
    i1, i2, i3 = cfg["icons"]
    return f"""
        <div class="al-model-card">
          <div class="al-model-title">
            <span class="material-symbols-outlined">psychology</span>
            Model interpretation
          </div>
          <div class="al-model-row">
            <span class="material-symbols-outlined">{html.escape(i1)}</span>
            <div>{line1}</div>
          </div>
          <div class="al-model-row">
            <span class="material-symbols-outlined">{html.escape(i2)}</span>
            <div>{line2}</div>
          </div>
          <div class="al-model-row" style="margin-bottom:0;">
            <span class="material-symbols-outlined">{html.escape(i3)}</span>
            <div>{line3}</div>
          </div>
        </div>
    """

# ---------------------------
# NEW: helper plotting
# ---------------------------
def _as_series(x, index):
    """Convert prob output to a 1D pandas Series aligned to df_used timestamps."""
    if x is None:
        return None
    if isinstance(x, pd.Series):
        return x.reindex(index)
    if isinstance(x, (list, tuple)):
        return pd.Series(list(x), index=index)
    try:
        import numpy as np
        if hasattr(x, "shape"):
            x = x.reshape(-1)
        return pd.Series(x, index=index)
    except Exception:
        return pd.Series(x, index=index)

def plot_feature_timeseries(
    *,
    core_df_raw: pd.DataFrame,
    df_used: pd.DataFrame,
    feature_cols: list[str],
    y_true,
    y_pred,
    prob_series: pd.Series,
    threshold: float,
    max_features: int = 6,
):
    """
    Feature-level charts to validate predictions vs actual signals.
    - Align to df_used timestamp range
    - Overlay predicted/true fault regions (via vertical shading)
    """
    if not feature_cols:
        st.info("No feature columns selected.")
        return

    # Keep within display range and avoid huge grids
    feature_cols = feature_cols[:max_features]

    # Build a common aligned dataframe on timestamp
    raw = core_df_raw.copy()
    raw = ensure_timestamp(raw)
    raw = raw.sort_values("timestamp")
    raw = raw[(raw["timestamp"] >= df_used["timestamp"].min()) & (raw["timestamp"] <= df_used["timestamp"].max())]
    raw = raw.set_index("timestamp")

    # Determine predicted alert regions on df_used timestamps
    ts_used = df_used["timestamp"]
    prob_used = prob_series.reindex(ts_used).fillna(method="ffill").fillna(method="bfill")
    above = (prob_used >= threshold).fillna(False)

    # True fault regions (binary only) if available
    true_fault = None
    try:
        true_fault = pd.Series(y_true, index=ts_used).astype(int)
    except Exception:
        true_fault = None

    rows = len(feature_cols)
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=[c for c in feature_cols],
    )

    for r, col in enumerate(feature_cols, start=1):
        if col not in raw.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=raw.index,
                y=raw[col],
                mode="lines",
                name=col if r == 1 else None,
                hovertemplate="Time=%{x}<br>Value=%{y:.3f}<extra></extra>",
                showlegend=False,
            ),
            row=r,
            col=1,
        )

        # Predicted-alert shading
        if above.any():
            start = None
            for i in range(len(above)):
                if above.iloc[i] and start is None:
                    start = ts_used.iloc[i]
                if start is not None and (not above.iloc[i] or i == len(above) - 1):
                    end = ts_used.iloc[i] if not above.iloc[i] else ts_used.iloc[i]
                    fig.add_vrect(
                        x0=start, x1=end,
                        opacity=0.10, line_width=0,
                        row=r, col=1
                    )
                    start = None

        # True-fault shading (if binary labels)
        if true_fault is not None and (true_fault == 1).any():
            start = None
            for i in range(len(true_fault)):
                if true_fault.iloc[i] == 1 and start is None:
                    start = ts_used.iloc[i]
                if start is not None and (true_fault.iloc[i] != 1 or i == len(true_fault) - 1):
                    end = ts_used.iloc[i] if true_fault.iloc[i] != 1 else ts_used.iloc[i]
                    fig.add_vrect(
                        x0=start, x1=end,
                        opacity=0.08, line_width=0,
                        row=r, col=1
                    )
                    start = None

    fig.update_layout(
        height=210 * rows,
        margin=dict(l=10, r=10, t=35, b=10),
        showlegend=False,
    )
    fig.update_xaxes(title_text="Time", row=rows, col=1)
    st.plotly_chart(fig, use_container_width=True)

def render_compare_models_view(
    *,
    results,
    display_model_choice: str,
    display_core_id: str,
    target_core_id: str,
    thresholds: dict,
):
    st.subheader("Compare Models")
    st.caption(f"Core: **{target_core_id}**")

    if results is None:
        st.info("Run analysis on a core first, then compare models.")
        st.stop()

    results_by_model = results["results_by_model"]
    compare_cache = st.session_state.setdefault("compare_results_by_core", {})
    core_cache = compare_cache.get(str(target_core_id), {})
    results_by_model_active = core_cache.get("results_by_model", {})

    all_models = [
        "Baseline RF (binary)",
        "IF + RF Hybrid (binary)",
        "LSTM-AE + RF Hybrid (binary)",
        "IF + RF Hybrid (3-label: 0/2/1)",
    ]

    selected_cmp_models = st.multiselect(
        "Select models to compare",
        options=all_models,
        default=st.session_state.get("cmp_selected_models", []),
        key="cmp_selected_models",
        format_func=lambda x: MODEL_LABELS.get(x, x),
    )

    if len(selected_cmp_models) > 4:
        st.caption("Showing first 4 selected models for readability.")
        selected_cmp_models = selected_cmp_models[:4]

    overlay_models = st.checkbox(
        "Overlay selected models on one chart",
        value=st.session_state.get("cmp_overlay_models", True),
        key="cmp_overlay_models",
        disabled=len(selected_cmp_models) < 2,
        help="Compare model score curves together on one timeline.",
    )

    run_compare = st.button("Run comparison", type="primary", use_container_width=True)

    if run_compare:
        if not selected_cmp_models:
            st.warning("Select at least one model to run comparison.")
            return
        with st.spinner("Running selected models..."):
            df_session = st.session_state.get("dataframe")
            if df_session is not None and "core_id" in df_session.columns:
                core_mask = df_session["core_id"].astype(str) == str(target_core_id)
                core_df_raw_cmp = ensure_timestamp(df_session[core_mask].copy())
                core_df_raw_cmp_3label = create_3label_dataset(core_df_raw_cmp.copy(), early_warning_days=15)
            else:
                core_df_raw_cmp, core_df_raw_cmp_3label = load_core_data(parquet_path, str(target_core_id))

            if core_df_raw_cmp is None or core_df_raw_cmp_3label is None:
                st.error("Could not load data for selected core.")
                return

            core_df_model = preprocess_hvac_mode(core_df_raw_cmp)
            core_df_model_3label = preprocess_hvac_mode(core_df_raw_cmp_3label)

            run_results = {}
            for choice in selected_cmp_models:
                artifacts = _load_artifacts_for_choice(choice)
                df_used_c, y_pred_c, prob_c, err_c, meta_c = _run_one_model(
                    choice,
                    core_df_model,
                    core_df_model_3label,
                    str(target_core_id),
                    artifacts,
                )

                run_results[choice] = {
                    "df_used": df_used_c,
                    "y_pred": y_pred_c,
                    "prob": prob_c,
                    "err": err_c,
                    "meta": meta_c,
                }

        compare_cache[str(target_core_id)] = {
            "results_by_model": run_results,
        }
        st.session_state["compare_results_by_core"] = compare_cache
        results_by_model_active = run_results
        st.success("Comparison results updated.")

    if not selected_cmp_models:
        st.info("No models selected yet. Pick one or more models above, then click Run comparison.")
        return

    # ---- plotting ----
    figs = []
    probs = []
    plot_rows = []

    for m in selected_cmp_models:
        r = results_by_model_active.get(m)
        if r is None or r.get("meta") is None or r.get("err"):
            st.warning(f"{MODEL_LABELS.get(m, m)}: not available yet for this core. Click **Run comparison**.")
            continue

        dfc = r["df_used"]
        pc = _as_series(r["prob"], index=dfc.index)
        if pc is None or pc.empty:
            st.warning(f"{MODEL_LABELS.get(m, m)}: no probability/score output.")
            continue

        thr_c = float(
            thresholds["3label"]
            if r["meta"].get("is_3label")
            else (
                thresholds["if"]
                if m.startswith("IF")
                else thresholds["lstm"]
                if m.startswith("LSTM")
                else thresholds["baseline"]
            )
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=dfc["timestamp"],
                y=pc,
                mode="lines",
                hovertemplate="Time=%{x}<br>Score=%{y:.1%}<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_hline(
            y=thr_c,
            line_dash="dash",
            annotation_text=f"Thr={thr_c:.0%}",
            annotation_position="top right",
        )
        fig.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=50, b=10),
            title=MODEL_LABELS.get(m, m),
        )

        figs.append(fig)
        probs.append(pc)
        plot_rows.append((m, dfc, pc, thr_c))

    if figs:
        y_max = max(float(p.max()) for p in probs)
        y_min = min(float(p.min()) for p in probs)
        pad = 0.05 * max(1e-9, (y_max - y_min))
        y0, y1 = y_min - pad, y_max + pad

        if overlay_models and len(plot_rows) >= 2:
            overlay_fig = go.Figure()
            colors = ["#FF7A00", "#1f77b4", "#2ca02c", "#d62728"]
            for i, (m, dfc, pc, thr_c) in enumerate(plot_rows[:4]):
                color = colors[i % len(colors)]
                overlay_fig.add_trace(
                    go.Scatter(
                        x=dfc["timestamp"],
                        y=pc,
                        mode="lines",
                        name=MODEL_LABELS.get(m, m),
                        line=dict(color=color, width=2),
                        hovertemplate=f"Model={MODEL_LABELS.get(m, m)}<br>Time=%{{x}}<br>Score=%{{y:.1%}}<extra></extra>",
                    )
                )
                overlay_fig.add_hline(
                    y=thr_c,
                    line_dash="dot",
                    line_color=color,
                    opacity=0.45,
                )
            overlay_fig.update_layout(
                height=420,
                margin=dict(l=10, r=10, t=50, b=10),
                title="Model score overlay",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            overlay_fig.update_yaxes(range=[y0, y1])
            st.plotly_chart(overlay_fig, use_container_width=True)
        else:
            cols = st.columns(2)
            for i, fig in enumerate(figs[:4]):
                fig.update_yaxes(range=[y0, y1])
                with cols[i % 2]:
                    st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# Page config + header
# ---------------------------
st.set_page_config(page_title="Dashboard", layout="wide")

with st.container(height=1, border=False):
    inject_css()

st.markdown(
    """
    <div class="al-header">
        <div class="al-header-title">HVAC Fault Detection &amp; Diagnosis</div>
    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# DATA + ARTIFACTS (from Configuration)
# ============================================================
parquet_path = st.session_state.get("data_path", "data/final_df_2.parquet")
art_dir = st.session_state.get("artifacts_dir", "artifacts") or "artifacts"
if (art_dir or "").strip() == ".":
    art_dir = "artifacts"

config = st.session_state.get("artifacts_config", {})
rf_baseline_path = config.get("rf_baseline_path", DEFAULT_ARTIFACTS.rf_baseline_path)
rf_baseline_feats_path = config.get("rf_baseline_feats_path", DEFAULT_ARTIFACTS.rf_baseline_feats_path)
rf_baseline_scalers_path = config.get("rf_baseline_scalers_path", DEFAULT_ARTIFACTS.rf_baseline_scalers_path)

rf_if_path = config.get("rf_if_path", DEFAULT_ARTIFACTS.rf_if_path)
iforest_models_path = config.get("iforest_models_path", DEFAULT_ARTIFACTS.iforest_models_path)
rf_if_feats_path = config.get("rf_if_feats_path", DEFAULT_ARTIFACTS.rf_if_feats_path)
rf_if_scalers_path = config.get("rf_if_scalers_path", DEFAULT_ARTIFACTS.rf_if_scalers_path)

rf_lstm_path = config.get("rf_lstm_path", DEFAULT_ARTIFACTS.rf_lstm_path)
lstm_models_path = config.get("lstm_models_path", DEFAULT_ARTIFACTS.lstm_models_path)
rf_lstm_feats_path = config.get("rf_lstm_feats_path", DEFAULT_ARTIFACTS.rf_lstm_feats_path)
rf_lstm_scalers_path = config.get("rf_lstm_scalers_path", DEFAULT_ARTIFACTS.rf_lstm_scalers_path)
seq_len = int(config.get("seq_len", DEFAULT_ARTIFACTS.seq_len))

rf_3_path = config.get("rf_3_path", DEFAULT_ARTIFACTS.rf_3_path)
iforest_3_path = config.get("iforest_3_path", DEFAULT_ARTIFACTS.iforest_3_path)
feats_3_path = config.get("feats_3_path", DEFAULT_ARTIFACTS.feats_3_path)
scalers_3_path = config.get("scalers_3_path", DEFAULT_ARTIFACTS.scalers_3_path)

# ============================================================
# FAST CORE LIST (LIGHTWEIGHT LOAD)
# ============================================================
core_ids_sorted = None
if "dataframe" in st.session_state and st.session_state["dataframe"] is not None:
    df_cached = st.session_state["dataframe"]
    if "core_id" in df_cached.columns:
        core_ids_sorted = sorted(df_cached["core_id"].astype(str).unique().tolist())
else:
    core_ids_sorted = load_core_ids(parquet_path)

if not core_ids_sorted:
    st.warning("No data loaded. Go to Configuration to load a dataset.")
    st.stop()

DEFAULT_CORE_ID = "67a0c7ffde52d3c9b2b7923d"
# If navigated from Global Overview (or similar), preselect this core and remember it
preselect_core = st.session_state.pop("core_dashboard_preselect_core", None)
if preselect_core is not None and str(preselect_core) in core_ids_sorted:
    st.session_state["core_dashboard_last_core"] = str(preselect_core)
# Use last-selected core so "Run analysis" doesn’t reset to page default
default_core = st.session_state.get("core_dashboard_last_core") or DEFAULT_CORE_ID
if default_core not in core_ids_sorted:
    default_core = core_ids_sorted[0]
default_index = core_ids_sorted.index(default_core)

# ============================================================
# PREDICTION SETTINGS
# ============================================================
DEFAULTS = {
    "threshold_mode"        : "Per-model",
    "threshold_custom"      : 0.70,
    "threshold_baseline"    : 0.70,
    "threshold_if"          : 0.55,
    "threshold_lstm"        : 0.22,
    "threshold_3label"      : 0.70,
    "rolling"               : 1,
}

st.session_state.setdefault("settings_applied", DEFAULTS.copy())
st.session_state.setdefault("settings_pending", st.session_state.settings_applied.copy())
st.session_state.setdefault("settings_modal_open", False)
st.session_state.setdefault("settings_action", None)

@st.dialog("Model settings", width="large")
def settings_dialog():
    """
    Modal settings editor:
    - Moving controls does NOT rerun the full page (form behavior).
    - Apply/Reset trigger analysis.
    - Cancel closes and discards pending edits.
    """
    s = st.session_state.settings_pending.copy()

    with st.form("core_settings_form", clear_on_submit=False):
        threshold_mode = st.radio(
            "Alert sensitivity mode",
            ["Per-model", "Custom (one value for all)"],
            horizontal=True,
            index=0 if s["threshold_mode"] == "Per-model" else 1,
            help="Higher threshold = fewer alerts (more precision). Lower = more alerts (more recall).",
        )

        rolling = st.slider(
            "Noise filtering (rolling mean)",
            1, 200, int(s["rolling"]), 1,
            help="Higher = smoother probability curve (fewer spikes).",
        )

        threshold_custom = float(s["threshold_custom"])
        threshold_baseline = float(s["threshold_baseline"])
        threshold_if = float(s["threshold_if"])
        threshold_lstm = float(s["threshold_lstm"])
        threshold_3label = float(s["threshold_3label"])

        if threshold_mode == "Custom (one value for all)":
            threshold_custom = st.slider(
                "Alert threshold",
                0.05, 0.99, float(s["threshold_custom"]), 0.01,
                help="e.g. 0.5 = 50%",
            )
        else:
            c1, c2 = st.columns(2)
            with c1:
                threshold_baseline = st.slider("Baseline RF", 0.05, 0.99, float(s["threshold_baseline"]), 0.01, help="e.g. 0.5 = 50%")
                threshold_lstm = st.slider("LSTM-AE + RF", 0.05, 0.99, float(s["threshold_lstm"]), 0.01, help="e.g. 0.5 = 50%")
            with c2:
                threshold_if = st.slider("IF + RF", 0.05, 0.99, float(s["threshold_if"]), 0.01, help="e.g. 0.5 = 50%")
                threshold_3label = st.slider("3-label IF + RF confidence", 0.05, 0.99, float(s["threshold_3label"]), 0.01, help="e.g. 0.5 = 50%")

        a1, a2, a3 = st.columns([1, 1, 1], vertical_alignment="center")
        with a1:
            apply_clicked = st.form_submit_button(
                "Apply",
                type="primary",
                use_container_width=True,
                key="settings_apply_btn",
            )
        with a2:
            cancel_clicked = st.form_submit_button(
                "Cancel",
                use_container_width=True,
                key="settings_cancel_btn",
            )
        with a3:
            reset_clicked = st.form_submit_button(
                "Reset",
                use_container_width=True,
                key="settings_reset_btn",
            )

    pending_next = {
        "threshold_mode": threshold_mode,
        "threshold_custom": float(threshold_custom),
        "threshold_baseline": float(threshold_baseline),
        "threshold_if": float(threshold_if),
        "threshold_lstm": float(threshold_lstm),
        "threshold_3label": float(threshold_3label),
        "rolling": int(rolling),
    }

    if apply_clicked:
        st.session_state.settings_pending = pending_next
        st.session_state.settings_applied = pending_next.copy()
        st.session_state.settings_action = "apply"
        st.session_state.settings_modal_open = False
        st.rerun()
    elif cancel_clicked:
        st.session_state.settings_pending = st.session_state.settings_applied.copy()
        st.session_state.settings_action = "cancel"
        st.session_state.settings_modal_open = False
        st.rerun()
    elif reset_clicked:
        st.session_state.settings_pending = DEFAULTS.copy()
        st.session_state.settings_applied = DEFAULTS.copy()
        st.session_state.settings_action = "reset"
        st.session_state.settings_modal_open = False
        st.rerun()
def request_autorun():
    st.session_state.auto_run_request = True
    # Safety defaults so current_params never NameErrors

# ============================================================
# USER INTERFACE (UPDATED: model comparison + feature selection)
# ============================================================
with st.container(border=True, key = "core_header_box"):
    col1, col2, col3, col4 = st.columns([4.5, 4.5, 1.4, 1.8], vertical_alignment="top", width="stretch")
    with col1:
        st.markdown('<span class="material-symbols-outlined al-icon-sm" style="vertical-align:middle;margin-right:4px;">precision_manufacturing</span> **Core**', unsafe_allow_html=True)
        selected_core = st.selectbox("Select Core ID", core_ids_sorted, index=default_index, help="Pick the unit you want to review.")

    with col2:
        st.markdown('<span class="material-symbols-outlined al-icon-sm" style="vertical-align:middle;margin-right:4px;">psychology</span> **Model**', unsafe_allow_html=True)
        model_options = [
            "Baseline RF (binary)",
            "IF + RF Hybrid (binary)",
            "LSTM-AE + RF Hybrid (binary)",
            "IF + RF Hybrid (3-label: 0/2/1)",
        ]
        model_choice = st.selectbox(
            "Choose Prediction Model Type:",
            model_options,
            index=1,
            format_func=lambda x: MODEL_LABELS.get(x, x),
            help="Select which model to run for this unit.",
        )

    with col3:
        st.markdown(
            '<span class="material-symbols-outlined al-icon-sm" style="vertical-align:middle;">settings</span>',
            unsafe_allow_html=True,
        )
        # Align action buttons with the selectbox input row.
        st.markdown('<div style="height: 40px;"></div>', unsafe_allow_html=True)
        if st.button("Settings", key="open_settings_modal", use_container_width=True, help="Model configuration"):
            st.session_state.settings_pending = st.session_state.settings_applied.copy()
            st.session_state.settings_modal_open = True

    with col4:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        # Keep vertical alignment consistent with Settings button.
        st.markdown('<div style="height: 40px;"></div>', unsafe_allow_html=True)
        if st.button(
            "Compare models",
            key="go_compare",
            help="Compare this model against others",
            use_container_width=True,
        ):
            st.session_state["core_dashboard_view"] = "compare"
            st.rerun()

    st.space("xsmall")
    run_clicked = st.button(
        "Analyze this unit",
        type="primary",
        use_container_width=True,
        help="Run the selected detection method for this unit.",
    )

st.space("small")

if st.session_state.get("settings_modal_open", False):
    settings_dialog()

# Process settings actions in one place (stable state transitions).
settings_action = st.session_state.pop("settings_action", None)
if settings_action in {"apply", "reset"}:
    st.session_state.settings_dirty = True
    st.session_state.auto_run_request = True

# auto-run trigger (unchanged)
if st.session_state.pop("auto_run_request", False):
    run_clicked = True

applied = st.session_state.settings_applied
rolling = applied["rolling"]

if applied["threshold_mode"] == "Custom (one value for all)":
    thr = applied["threshold_custom"]
    threshold_baseline = threshold_if = threshold_lstm = threshold_3label = thr
else:
    threshold_baseline = applied["threshold_baseline"]
    threshold_if = applied["threshold_if"]
    threshold_lstm = applied["threshold_lstm"]
    threshold_3label = applied["threshold_3label"]

thresholds = {
    "baseline": threshold_baseline,
    "if": threshold_if,
    "lstm": threshold_lstm,
    "3label": threshold_3label,
}

current_params = {
    "core_id": str(selected_core),
    "model_choice": model_choice,
    "thresholds": dict(thresholds),
    "rolling": rolling,
    "seq_len": int(seq_len),
    "data_path": parquet_path,
    "artifacts_dir": art_dir,
    "config": dict(config),
}

# ============================================================
# RUN INFERENCE (UPDATED: run primary + optional multi-model)
# ============================================================
def _load_artifacts_for_choice(choice: str, progress_cb=None):
    if choice == "LSTM-AE + RF Hybrid (binary)":
        return load_lstm_artifacts_with_progress(
            art_dir, config,
            (lambda pct, msg: progress_cb(pct, msg)) if progress_cb else (lambda pct, msg: None),
        )
    return load_artifacts_for_model(art_dir, config, choice)

def _run_one_model(choice: str, core_df_model, core_df_model_3label, core_id: str, artifacts):
    df_used, y_pred, prob, err, meta = run_model_with_timeout(
        model_choice=choice,
        core_id=str(core_id),
        core_df_model=core_df_model,
        core_df_model_3label=core_df_model_3label,
        artifacts=artifacts,
        thresholds=thresholds,
        rolling=rolling,
        seq_len=int(seq_len),
        art_dir=art_dir,
        config=config,
    )
    return df_used, y_pred, prob, err, meta

if run_clicked:
    progress = st.progress(0, text="Loading core data...")

    df_session = st.session_state.get("dataframe")
    if df_session is not None and "core_id" in df_session.columns:
        core_mask = df_session["core_id"].astype(str) == str(selected_core)
        core_df_raw = ensure_timestamp(df_session[core_mask].copy())
        core_df_raw_3label = create_3label_dataset(core_df_raw.copy(), early_warning_days=15)
    else:
        core_df_raw, core_df_raw_3label = load_core_data(parquet_path, str(selected_core))

    if core_df_raw is None or core_df_raw_3label is None:
        progress.empty()
        st.error("Could not load data for this core. Check Configuration settings.")
        st.stop()

    progress.progress(0.35, text="Preparing features...")
    core_df_model = preprocess_hvac_mode(core_df_raw)
    core_df_model_3label = preprocess_hvac_mode(core_df_raw_3label)

    models_to_run = [model_choice]
    results_by_model = {}

    for i, choice in enumerate(models_to_run):
        pct0 = 0.45 + 0.5 * (i / max(1, len(models_to_run)))
        progress.progress(pct0, text=f"Loading artifacts: {MODEL_LABELS.get(choice, choice)}")

        def _cb(pct, msg):
            # map LSTM loading progress into this model's slice
            base = pct0
            span = 0.12
            progress.progress(min(base + span * pct, 0.95), text=msg)

        artifacts = _load_artifacts_for_choice(choice, progress_cb=_cb)
        progress.progress(min(pct0 + 0.15, 0.95), text=f"Running inference: {MODEL_LABELS.get(choice, choice)}")
        df_used, y_pred, prob, err, meta = _run_one_model(
            choice, core_df_model, core_df_model_3label, str(selected_core), artifacts
        )

        results_by_model[choice] = {
            "df_used": df_used,
            "y_pred": y_pred,
            "prob": prob,
            "err": err,
            "meta": meta,
            # Reuse on reruns (skip LSTM: artifact dict includes heavy Keras models)
            "artifacts": None
            if choice == "LSTM-AE + RF Hybrid (binary)"
            else artifacts,
        }

    progress.progress(1.0, text="Done")
    progress.empty()

    st.session_state["core_results"] = {
        "core_df_raw": core_df_raw,
        "core_df_raw_3label": core_df_raw_3label,
        "core_df_model": core_df_model,
        "core_df_model_3label": core_df_model_3label,
        "results_by_model": results_by_model,   # NEW
    }
    
    st.session_state["core_results_params"] = current_params

results = st.session_state.get("core_results")
if results is None:
    st.info("Select a core and model, then click Run analysis.")
    st.stop()

last_params = st.session_state.get("core_results_params")
params_stale = last_params is None or last_params != current_params
# Use previous run's selection for display when stale, so cached results match; otherwise use current UI
display_model_choice = (last_params.get("model_choice", model_choice) if params_stale and last_params else model_choice)
display_core_id = str(last_params.get("core_id", selected_core) if params_stale and last_params else selected_core)

if st.session_state.get("core_dashboard_view") == "compare":
    with st.container(border=True, key="compare_models_section"):
        render_compare_models_view(
            results=results,
            display_model_choice=display_model_choice,
            display_core_id=display_core_id,
            target_core_id=str(selected_core),
            thresholds=thresholds,
        )
        st.markdown("---")
        if st.button("← Back to core dashboard", key="back_to_core_dashboard", use_container_width=True):
            st.session_state["core_dashboard_view"] = "dashboard"
            st.rerun()
    st.stop()

if params_stale:
    prev_core = last_params.get("core_id", "previous") if last_params else "previous"
    prev_model = last_params.get("model_choice", "previous") if last_params else "previous"
    st.info(
        f"Showing results for core {prev_core} with {MODEL_LABELS.get(prev_model, prev_model)}. "
        "Click Run analysis to update."
    )

core_df_raw = results["core_df_raw"]
core_df_raw_3label = results["core_df_raw_3label"]
core_df_model = results["core_df_model"]
core_df_model_3label = results["core_df_model_3label"]
results_by_model = results["results_by_model"]

# Active (primary) model outputs
primary = results_by_model.get(display_model_choice)
if primary is None:
    st.error("Primary model results not found. Please rerun analysis.")
    st.stop()

df_used = primary["df_used"]
y_pred = primary["y_pred"]
prob = primary["prob"]
err = primary["err"]
meta = primary["meta"]
# Reuse artifacts from the run; avoid reloading joblibs on every Streamlit rerun.
primary_stored = primary.get("artifacts") if primary else None
if display_model_choice == "LSTM-AE + RF Hybrid (binary)":
    # Full artifact dict is not stored (avoids Keras in session); reload light RF+feats for key predictors.
    artifacts = load_lstm_predictor_artifacts_only(art_dir, config)
elif primary_stored is not None:
    artifacts = primary_stored
else:
    artifacts = _load_artifacts_for_choice(display_model_choice)

if meta is None:
    if err:
        st.error(err)
        lstm_detail = st.session_state.get(LSTM_LOAD_ERROR_KEY)
        if lstm_detail:
            st.error(lstm_detail)
    else:
        st.error("Model metadata missing. Please check model selection.")
    st.stop()

report_labels = meta["report_labels"]
report_names = meta["report_names"]
title = meta["title"]
is_3label = meta["is_3label"]

fault_type = (
    fault_types.loc[fault_types["core_id"].astype(str) == str(display_core_id), "fault_type"].squeeze()
)
fault_type = fault_type if isinstance(fault_type, str) else "Unknown"

active_thr = thresholds["3label"] if is_3label else (
    thresholds["if"] if display_model_choice.startswith("IF") else
    thresholds["lstm"] if display_model_choice.startswith("LSTM") else
    thresholds["baseline"]
)

clean_model_label = MODEL_LABELS.get(display_model_choice, display_model_choice)
if title.startswith(display_model_choice):
    title = title.replace(display_model_choice, clean_model_label, 1)

# Per-core key predictors: features that correlate with fault probability for THIS core (driving the alerts)
def _get_core_key_predictors(df_used, prob, artifacts: dict | None, model_choice: str, core_id: str, min_corr: float = 0.05, max_display: int = 15):
    """Features that move with predicted fault probability for this core. Returns list of (name, correlation)."""
    if df_used is None or prob is None or artifacts is None or not isinstance(artifacts, dict):
        return []
    prob = np.asarray(prob).ravel()
    if len(prob) < 2:
        return []
    if model_choice == "Baseline RF (binary)" or model_choice == "Baseline Random Forest (Binary)":
        rf, feats = artifacts.get("rf_baseline"), artifacts.get("baseline_feats")
    elif "IF + RF" in model_choice and "3-label" not in model_choice:
        rf, feats = artifacts.get("rf_if"), artifacts.get("if_feats")
    elif "LSTM" in model_choice:
        rf, feats = artifacts.get("rf_lstm"), artifacts.get("lstm_feats")
    elif "3-label" in model_choice or "3-Class" in model_choice:
        rf, feats = artifacts.get("rf_3"), artifacts.get("feats_3")
    else:
        rf, feats = None, None
    if rf is None or feats is None:
        return []
    names = getattr(rf, "feature_names_in_", None)
    if names is None:
        names = list(feats) if hasattr(feats, "__iter__") and not isinstance(feats, str) else []
    names = list(names) if names is not None else []
    if len(names) == 0:
        return []
    n = min(len(prob), len(df_used))
    prob = prob[:n]
    out = []
    for name in names:
        if name not in df_used.columns:
            continue
        col = np.asarray(df_used[name].values, dtype=float).ravel()[:n]
        col = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(col) < 1e-12:
            continue
        corr = np.corrcoef(col, prob)[0, 1]
        corr = float(corr) if np.isscalar(corr) else float(corr.flat[0])
        if np.isnan(corr):
            continue
        if corr >= min_corr:
            out.append((str(name), corr))
    out.sort(key=lambda x: -x[1])
    return out[:max_display]

core_top_predictors = _get_core_key_predictors(df_used, prob, artifacts, display_model_choice, str(display_core_id))

if err:
    st.error(err)
    lstm_detail = st.session_state.get(LSTM_LOAD_ERROR_KEY)
    if lstm_detail:
        st.error(lstm_detail)
    st.stop()


# ============================================================
# MAIN DISPLAY (UPDATED: score timeline + threshold visuals + feature charts)
# ============================================================
with st.container(border=True, key="core_kpi_box"):
    if is_3label:
        y_true = core_df_raw_3label["label"].values
    else:
        y_true = core_df_raw["label"].values

    unit_flagged = (np.asarray(y_pred) == 1).any() if not is_3label else (np.asarray(y_pred) > 0).any()

    status_text = "Needs inspection" if unit_flagged else "Looks normal"
    status_class = "al-status-banner--needs-inspection" if unit_flagged else "al-status-banner--normal"
    status_icon = "warning" if unit_flagged else "check_circle"
    st.markdown(
        f'<div class="al-status-banner {status_class}">'
        f'<span class="material-symbols-outlined">{status_icon}</span>'
        f'<span>{html.escape(status_text)}</span></div>',
        unsafe_allow_html=True,
    )
    
    st.space("small")

    card_html = _get_model_interpretation_card_html(display_model_choice)
    pills_html = render_context_row(
        fault_type=fault_type,
        threshold=active_thr,
        rolling=rolling,
        start_ts=df_used["timestamp"].min(),
        end_ts=df_used["timestamp"].max(),
    )
    st.markdown(
        f'<div class="al-model-interp-row">'
        f'<div class="al-model-interp-left">{card_html}</div>'
        f'<div class="al-model-interp-right">{pills_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # --- Timeline (labels/preds) ---
    with st.container(border=True):
        plot_timeline(df_used, y_true, y_pred, prob, title=title, is_3label=is_3label, threshold=float(active_thr) if prob is not None else None)
        st.markdown(
            """<div class="al-soft-note" style="text-align: right;">Tip: Hover the timeline for exact timestamps and labels. Dashed line = alert threshold on prob/score axis.</div>""",
            unsafe_allow_html=True
        )

    st.space("small")
    # --- Key predictors (top features driving faults for THIS core) ---
    def _key_predictors_html(top):
        if not top:
            return (
                '<div class="al-key-predictors-card">'
                '<div class="al-model-title"><span class="material-symbols-outlined al-icon-sm">insights</span>Key predictors</div>'
                '<p style="margin:0;font-size:13px;color:#6B7280;">No features strongly correlated with fault probability for this core. Try another core or model.</p></div>'
            )
        max_corr = max((p[1] for p in top), default=1.0) or 1.0
        items = "".join(
            f'<span class="go-key-predictors__item">{html.escape(name)}<span>{(c / max_corr):.0%}</span></span>'
            for name, c in top
        )
        return (
            '<div class="al-key-predictors-card">'
            '<div class="al-model-title"><span class="material-symbols-outlined al-icon-sm">insights</span>Key predictors</div>'
            '<p class="al-key-predictors-desc">Features that move with fault probability for this core (relative strength)</p>'
            f'<div class="go-key-predictors__list">{items}</div></div>'
        )
    st.markdown(_key_predictors_html(core_top_predictors), unsafe_allow_html=True)
    st.space("small")

# ============================================================
# TABS — fragment so switching tabs only reruns this block (no full-page rerun)
# ============================================================
@st.fragment
def _core_tabs():
    st.space("medium")
    tab = st.segmented_control(
        label="controls",
        options=["Diagnostics", "Machine Learning", "Anomaly & Sensors", "Curves"],
        selection_mode="single",
        label_visibility="collapsed",
        default=st.session_state.get("active_tab", "Diagnostics"),
        key="active_tab",
        width="stretch",
    )
    st.space("small")

    if tab == "Diagnostics":
        if display_model_choice.endswith("(binary)"):
            _render_binary_diagnostics_details(
                model_choice=display_model_choice,
                core_id=str(display_core_id),
                y_true=y_true,
                prob=prob,
                thresholds=thresholds,
                artifacts=artifacts,
                df_used=df_used,
            )
        else:
            _render_3label_breakdown(
                core_id=str(display_core_id),
                y_true=y_true,
                y_pred=y_pred,
                df_used=df_used,
                thresholds=thresholds,
                artifacts=artifacts,
            )

    if tab == "Machine Learning":
        render_quick_kpis_row(
            model_choice=display_model_choice,
            core_id=str(display_core_id),
            y_true=y_true,
            y_pred=y_pred,
            prob=prob,
            report_labels=report_labels,
            report_names=report_names,
            thresholds=thresholds,
            artifacts=artifacts,
            df_used=df_used,
        )
        st.space("small")
        render_diagnostics_tab(
            model_choice=display_model_choice,
            core_id=str(display_core_id),
            y_true=y_true,
            y_pred=y_pred,
            prob=prob,
            report_labels=report_labels,
            report_names=report_names,
            thresholds=thresholds,
            artifacts=artifacts,
            df_used=df_used,
        )

    if tab == "Anomaly & Sensors":
        render_anomaly_and_sensors_tab(
            model_choice=display_model_choice,
            core_df_raw=core_df_raw,
            df_used=df_used,
        )

    if tab == "Curves":
        render_curves_tab(
            model_choice=display_model_choice,
            y_true=y_true,
            prob=prob,
            threshold=active_thr,
        )

_core_tabs()
