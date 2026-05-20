"""UI rendering helpers for dashboard tabs.

This module keeps `1_Core_Dashboard.py` lean by moving tab contents (diagnostics,
anomaly/sensors, curves) into reusable functions.

Important: These functions render Streamlit UI and should not change the overall
layout structure (tabs/sections) defined by the dashboard page.
"""

from __future__ import annotations
import html
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


from modules.metrics_utils import compute_binary_kpis, compute_early_kpis, get_classification_report
from modules.model_utils import align_to_model_features
from modules.plot_utils import plot_confusion, plot_scores
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.metrics import precision_recall_fscore_support

def _vspace(px: int = 10) -> str:
    return f'<div style="height:{px}px;"></div>'

def is_3label_model(model_choice: str) -> bool:
    return "3-label" in model_choice or "3-" in model_choice

def _kpi_class(title: str, value_float: float) -> str:
    t = title.lower()

    if "positive rate" in t:
        # "too quiet" or "too noisy" -> warn, otherwise neutral
        if value_float < 0.01 or value_float > 0.40:
            return "kpi-warn"
        return "kpi-neutral"

    # default score-like metrics
    if value_float >= 0.80:
        return "kpi-good"
    if value_float >= 0.60:
        return "kpi-warn"
    return "kpi-bad"

def _graph_note(title: str, body: str, icon: str = "info") -> None:
    """Compact, user-facing description block (no emojis)."""
    st.markdown(
        f"""
        <div style="
          border:1px solid rgba(0,0,0,0.08);
          background:rgba(0,0,0,0.02);
          border-radius:12px;
          padding:10px 12px;
          margin-top:8px;
          line-height:1.45;
        ">
          <div style="display:flex; align-items:center; gap:8px; font-weight:700; margin-bottom:6px;">
            {_mi(icon)}{title}
          </div>
          <div style="opacity:.9; font-size:13px;">{body}</div>
        </div>
        { _vspace(20) }
        """,
        unsafe_allow_html=True,
    )

def render_section_card(title: str, lines: list[str], icons: list[str], *, key: str | None = None) -> None:
    """Reusable description card (Material icons + 2-3 lines)."""
    kid = f' data-key="{html.escape(key)}"' if key else ""
    # key on a wrapper div so you can style it if you want
    st.markdown(
        f"""
        <div class="al-model-card" {kid}>
          <div class="al-model-title">
            <span class="material-symbols-outlined">info</span>
            {html.escape(title)}
          </div>

          {"".join([
            f'''<div class="al-model-row">
              <span class="material-symbols-outlined">{html.escape(icons[i])}</span>
              <div>{lines[i]}</div>
            </div>
            ''' for i in range(min(len(lines), len(icons)))
          ])}
        </div>
        """,
        unsafe_allow_html=True,
    )
    
def _band(v: float, cuts=(0.95, 0.85, 0.70)) -> str:
    """Return band label for a 0–1 metric."""
    if v >= cuts[0]:
        return "very_high"
    if v >= cuts[1]:
        return "high"
    if v >= cuts[2]:
        return "medium"
    return "low"


def _kpi_subtitle(title: str, value_float: float) -> str:
    t = title.lower().strip()

    # ---- Precision ----
    if "precision" in t:
        b = _band(value_float)
        return {
            "very_high": "Alerts are usually correct",
            "high": "Most alerts look valid",
            "medium": "Mixed alert quality",
            "low": "Many alerts may be false",
        }[b]

    # ---- Recall ----
    if "recall" in t:
        b = _band(value_float)
        return {
            "very_high": "Catches most true events",
            "high": "Catches many true events",
            "medium": "Misses some events",
            "low": "Misses many events",
        }[b]

    # ---- F1 ----
    if "f1" in t:
        b = _band(value_float)
        return {
            "very_high": "Strong overall tradeoff",
            "high": "Good tradeoff",
            "medium": "Moderate tradeoff",
            "low": "Weak tradeoff",
        }[b]

    # ---- Positive rate / alert volume ----
    # Don't label as "typical" without a baseline. Just describe volume.
    if "positive rate" in t or "pred>0 rate" in t:
        v = value_float
        if v < 0.005:
            return "Very low alert volume"
        if v < 0.02:
            return "Low alert volume"
        if v < 0.10:
            return "Moderate alert volume"
        if v < 0.30:
            return "High alert volume"
        return "Very high alert volume"

    return ""

ANOMALY_SENSOR_DESCRIPTIONS = {
    "Baseline RF (binary)": {
        "sensor": {
            "title": "Sensor trend",
            "icons": ["timeline", "visibility", "search"],
            "lines": [
                "Shows the raw sensor feature over time for the selected unit.",
                "Look for sustained shifts or unusual patterns during true fault periods.",
                "Use this to sanity-check what physical signal might be driving alerts.",
            ],
        },
        "anomaly": {
            "title": "Anomaly score",
            "icons": ["insights", "do_not_disturb_on", "check_circle"],
            "lines": [
                "This model does not produce a separate anomaly score.",
                "Use the timeline probability and sensor trends to interpret behavior.",
                "If you want anomaly scoring, switch to the IF+RF or LSTM-AE+RF model.",
            ],
        },
    },
    "IF + RF Hybrid (binary)": {
        "sensor": {
            "title": "Sensor trend",
            "icons": ["timeline", "visibility", "search"],
            "lines": [
                "Shows the selected sensor feature over time for this core.",
                "Look for spikes, level shifts, or regime changes near predicted fault points.",
                "Use it to validate whether alerts coincide with meaningful sensor movement.",
            ],
        },
        "anomaly": {
            "title": "Isolation Forest score",
            "icons": ["query_stats", "trending_up", "check_circle"],
            "lines": [
                "Isolation Forest scores how unusual the current pattern is vs normal operation.",
                "Look for score spikes that precede or overlap fault labels and predicted faults.",
                "Higher spikes typically indicate rare behavior that may trigger downstream alerts.",
            ],
        },
    },
    "LSTM-AE + RF Hybrid (binary)": {
        "sensor": {
            "title": "Sensor trend",
            "icons": ["timeline", "visibility", "search"],
            "lines": [
                "Shows the selected sensor feature over time for this core.",
                "Look for gradual drift or periodic changes leading up to failures.",
                "Use it to connect sequence anomalies to real physical sensor behavior.",
            ],
        },
        "anomaly": {
            "title": "LSTM Autoencoder score",
            "icons": ["memory", "show_chart", "check_circle"],
            "lines": [
                "The autoencoder score measures how far the recent sensor sequence deviates from normal.",
                "Look for rising score before failure periods (early warning) and peaks during faults.",
                "This is best for time-dependent faults where the lead-up pattern matters.",
            ],
        },
    },
    "IF + RF Hybrid (3-label: 0/2/1)": {
        "sensor": {
            "title": "Sensor trend",
            "icons": ["timeline", "visibility", "search"],
            "lines": [
                "Shows the selected sensor feature over time for this core.",
                "Compare sensor behavior across Normal, Pre-Failure, and Failure periods.",
                "Use it to spot what changes earliest during Pre-Failure (label 2).",
            ],
        },
        "anomaly": {
            "title": "Isolation Forest score",
            "icons": ["query_stats", "trending_up", "check_circle"],
            "lines": [
                "Isolation Forest highlights unusual behavior that may map to Pre-Failure or Failure.",
                "Look for elevated score during Pre-Failure regions (label 2) before Failure begins.",
                "If score rises early, it supports early detection and intervention workflows.",
            ],
        },
    },
}

def _render_kpi_card(
    title: str,
    value: str,
    help_text: str | None = None,
    *,
    subtitle_override: str | None = None,
    force_class: str | None = None,
) -> None:
    # Try to parse numeric value for styling
    try:
        v = float(value)
    except Exception:
        v = None

    kpi_cls = force_class if force_class is not None else (_kpi_class(title, v) if v is not None else "kpi-neutral")
    subtitle = subtitle_override if subtitle_override is not None else (_kpi_subtitle(title, v) if v is not None else "")

    tooltip_html = ""
    if help_text:
        safe = html.escape(help_text)
        tooltip_html = f"""
        <span class="al-info-wrap">
          <span class="al-info">i</span>
          <span class="al-tooltip">{safe}</span>
        </span>
        """

    st.markdown(
        f"""
        <div class="al-card {kpi_cls}">
          <div class="al-card-header">
            <div class="al-card-title">{html.escape(title)}</div>
            {tooltip_html}
          </div>
          <div class="al-card-value">{html.escape(value)}</div>
          <div class="al-card-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
KPI_HELP_BINARY = {
    "Precision": "Of all alerts the model raised, how many were real faults? Higher = fewer false alarms.",
    "Recall": "Of all real fault points, how many did the model catch? Higher = fewer missed faults.",
    "F1": "Single score that balances precision and recall (harmonic mean).",
    "Positive rate": "How often the model is flagging fault (fraction of timestamps predicted as fault).",
}

KPI_HELP_EARLY = {
    "Early Precision": "Of all early warnings, how many occurred during a true pre-fail/fail period? Higher = fewer false alarms.",
    "Early Recall": "Of all true pre-fail/fail periods, how many did we warn for? Higher = fewer misses.",
    "Early F1": "Balance of early precision and early recall.",
    "Positive rate": "How often the model is in an alert state (pred label > 0).",
}


def render_quick_kpis(*,
    model_choice: str,
    core_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob: np.ndarray | None,
    report_labels: list,
    report_names: list,
    thresholds: dict,
    artifacts: dict,
    df_used: pd.DataFrame,
) -> None:
    if model_choice.endswith("(binary)"):
        has_faults = (np.asarray(y_true) == 1).any()
        precision, recall, f1 = compute_binary_kpis(y_true, y_pred)
        pos_rate = (y_pred == 1).mean()
        if not has_faults:
            _render_kpi_card("Precision", "N/A", KPI_HELP_BINARY["Precision"], subtitle_override="No faults in this period", force_class="kpi-neutral")
            _render_kpi_card("Recall", "N/A", KPI_HELP_BINARY["Recall"], subtitle_override="No faults in this period", force_class="kpi-neutral")
            _render_kpi_card("F1", "N/A", KPI_HELP_BINARY["F1"], subtitle_override="No faults in this period", force_class="kpi-neutral")
            _render_kpi_card("Positive rate", f"{pos_rate:.1%}", KPI_HELP_BINARY["Positive rate"], subtitle_override="No alerts in this period", force_class="kpi-neutral")
        else:
            _render_kpi_card("Precision", f"{precision:.3f}", KPI_HELP_BINARY["Precision"])
            _render_kpi_card("Recall", f"{recall:.3f}", KPI_HELP_BINARY["Recall"])
            _render_kpi_card("F1", f"{f1:.3f}", KPI_HELP_BINARY["F1"])
            _render_kpi_card("Positive rate", f"{pos_rate:.1%}", KPI_HELP_BINARY["Positive rate"])
    else:
        has_faults = (np.asarray(y_true) > 0).any()
        precision, recall, f1 = compute_early_kpis(y_true, y_pred)
        binary_pred = (np.asarray(y_pred) > 0).astype(int)
        pos_rate = (binary_pred == 1).mean()
        if not has_faults:
            _render_kpi_card("Early Precision", "N/A", KPI_HELP_EARLY["Early Precision"], subtitle_override="No faults in this period", force_class="kpi-neutral")
            _render_kpi_card("Early Recall", "N/A", KPI_HELP_EARLY["Early Recall"], subtitle_override="No faults in this period", force_class="kpi-neutral")
            _render_kpi_card("Early F1", "N/A", KPI_HELP_EARLY["Early F1"], subtitle_override="No faults in this period", force_class="kpi-neutral")
            _render_kpi_card("Positive rate", f"{pos_rate:.1%}", KPI_HELP_EARLY["Positive rate"], subtitle_override="No alerts in this period", force_class="kpi-neutral")
        else:
            _render_kpi_card("Early Precision", f"{precision:.3f}", KPI_HELP_EARLY["Early Precision"])
            _render_kpi_card("Early Recall", f"{recall:.3f}", KPI_HELP_EARLY["Early Recall"])
            _render_kpi_card("Early F1", f"{f1:.3f}", KPI_HELP_EARLY["Early F1"])
            _render_kpi_card("Positive rate", f"{pos_rate:.1%}", KPI_HELP_EARLY["Positive rate"])


def render_quick_kpis_row(*,
    model_choice: str,
    core_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob: np.ndarray | None,
    report_labels: list,
    report_names: list,
    thresholds: dict,
    artifacts: dict,
    df_used: pd.DataFrame,
) -> None:
    """Render Precision, Recall, F1, Positive rate in one row (4 columns)."""
    cols = st.columns(4)
    if model_choice.endswith("(binary)"):
        has_faults = (np.asarray(y_true) == 1).any()
        precision, recall, f1 = compute_binary_kpis(y_true, y_pred)
        pos_rate = (y_pred == 1).mean()
        titles = ("Precision", "Recall", "F1", "Positive rate")
        help_texts = (KPI_HELP_BINARY["Precision"], KPI_HELP_BINARY["Recall"], KPI_HELP_BINARY["F1"], KPI_HELP_BINARY["Positive rate"])
        if not has_faults:
            values = ("N/A", "N/A", "N/A", f"{pos_rate:.1%}")
            sub_override = ("No faults in this period", "No faults in this period", "No faults in this period", "No alerts in this period")
            for i, (title, val, help_t, sub) in enumerate(zip(titles, values, help_texts, sub_override)):
                with cols[i]:
                    _render_kpi_card(title, val, help_t, subtitle_override=sub, force_class="kpi-neutral")
        else:
            values = (f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}", f"{pos_rate:.1%}")
            for i, (title, val, help_t) in enumerate(zip(titles, values, help_texts)):
                with cols[i]:
                    _render_kpi_card(title, val, help_t)
    else:
        has_faults = (np.asarray(y_true) > 0).any()
        precision, recall, f1 = compute_early_kpis(y_true, y_pred)
        binary_pred = (np.asarray(y_pred) > 0).astype(int)
        pos_rate = (binary_pred == 1).mean()
        titles = ("Early Precision", "Early Recall", "Early F1", "Positive rate")
        help_texts = (KPI_HELP_EARLY["Early Precision"], KPI_HELP_EARLY["Early Recall"], KPI_HELP_EARLY["Early F1"], KPI_HELP_EARLY["Positive rate"])
        if not has_faults:
            values = ("N/A", "N/A", "N/A", f"{pos_rate:.1%}")
            sub_override = ("No faults in this period", "No faults in this period", "No faults in this period", "No alerts in this period")
            for i, (title, val, help_t, sub) in enumerate(zip(titles, values, help_texts, sub_override)):
                with cols[i]:
                    _render_kpi_card(title, val, help_t, subtitle_override=sub, force_class="kpi-neutral")
        else:
            values = (f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}", f"{pos_rate:.1%}")
            for i, (title, val, help_t) in enumerate(zip(titles, values, help_texts)):
                with cols[i]:
                    _render_kpi_card(title, val, help_t)


def render_diagnostics_tab(
    *,
    model_choice: str,
    core_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob: np.ndarray | None,
    report_labels: list,
    report_names: list,
    thresholds: dict,
    artifacts: dict,
    df_used,
) -> None:
    """Render Diagnostics tab with user-focused descriptions."""

    # Optional header for context
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;">
          <div style="font-weight:700; display:flex; align-items:center; gap:8px;">
            {_mi("fact_check")}Diagnostics
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    st.space("small")
    left, right = st.columns(2)

    with left:
        if is_3label_model(model_choice):
            cm_labels = [0, 2, 1]
            cm_names  = ["Normal", "Pre-Failure", "Failure"]
            cm_title  = "Confusion Matrix — Early Warning Performance"
        else:
            cm_labels = [0, 1]
            cm_names  = ["Normal", "Fault"]
            cm_title  = "Confusion Matrix — Normal vs Fault"
        plot_confusion(
            y_true,
            y_pred,
            labels=cm_labels,
            class_names=cm_names,
        )


    with right:
        try:
            st.space("small")
            rep = get_classification_report(y_true, y_pred, report_labels, report_names)
            st.code(rep)
        except Exception as e:
            st.warning(f"Could not compute classification report: {e}")
   
    left, right = st.columns(2)  
    with left:
        # User-facing description for confusion matrix
        is_3label = "3-label" in (model_choice or "").lower() or "3-" in (model_choice or "")
        if is_3label:
            cm_desc = (
                "This matrix shows where the model is confusing Normal (0), Pre-Failure (2), and Failure (1). "
                "For early warning, focus on whether Pre-Failure (2) is being predicted at all, and whether "
                "true Pre-Failure points are misclassified as Normal (missed early warnings)."
            )
        else:
            cm_desc = (
                "This matrix shows how often the model predicts Normal (0) vs Fault (1). "
                "If you care more about catching faults, focus on reducing false negatives "
                "(true faults predicted as Normal). If you care more about avoiding nuisance alerts, "
                "focus on reducing false positives."
            )
        _graph_note("How to use this chart", cm_desc, icon="grid_view")

        _graph_note(
            "What to look for",
            (
                "Diagonal cells (top-left to bottom-right) are correct predictions. "
                "Large off-diagonal cells indicate systematic confusion that may require threshold tuning "
                "or retraining (especially if Pre-Failure is rare)."
            ),
            icon="search"
        )

    with right:
        _graph_note(
            "How to read the report",
            (
                "<strong>Precision</strong> answers: “When the model raises an alert, how often is it correct?” "
                "(lower precision = more nuisance alerts). "
                "<strong>Recall</strong> answers: “Of all real events, how many did we catch?” "
                "(lower recall = missed events). "
                "<strong>F1</strong> balances both. "
                "Use these to decide whether to tune thresholds toward fewer alerts or earlier detection."
            ),
            icon="description"
        )

        # If you have prob available, add a quick, user-facing probability note
        if prob is not None and len(prob) > 0:
            # Pick a sensible active threshold label for messaging
            thr = None
            if "3-label" in (model_choice or "").lower() or "3-" in (model_choice or ""):
                thr = thresholds.get("3label")
            elif (model_choice or "").startswith("IF"):
                thr = thresholds.get("if")
            elif (model_choice or "").startswith("LSTM"):
                thr = thresholds.get("lstm")
            else:
                thr = thresholds.get("baseline")

            prob_desc = (
                f"The model outputs a confidence/probability per timestamp. "
                f"Your current alert threshold is <code>{thr:.0%}</code>. "
                "Raising the threshold typically reduces alerts (higher precision, lower recall). "
                "Lowering it increases early detection but may create more nuisance alerts."
            ) if thr is not None else (
                "The model outputs a confidence/probability per timestamp. "
                "Adjusting the threshold changes how often the system alerts."
            )
            _graph_note("Probability & threshold behavior", prob_desc, icon="tune")

def _render_binary_diagnostics_details(
    *,
    model_choice: str,
    core_id: str,
    y_true: np.ndarray,
    prob: np.ndarray | None,
    thresholds: dict,
    artifacts: dict,
    df_used: pd.DataFrame | None = None,
) -> None:
    """
    Compact binary diagnostics in the same visual style as the 3-label breakdown:
      - Recent alerts (10 most recent, left column)
      - Material icons + colored pills, summary table, probability distribution
      - Minimal vertical whitespace (but with intentional spacing via _vspace)
    """

    if prob is None or len(prob) == 0:
        return

    y_true = np.asarray(y_true)
    prob = np.asarray(prob)

    # --- pick active threshold + scaler dict (same logic as before) ---
    if model_choice == "Baseline RF (binary)":
        current_threshold = thresholds.get("baseline", 0.5)
        scaler_dict = artifacts.get("baseline_scalers")
        model_tag = "Baseline Random Forest"
        aux_tag = None
    elif model_choice == "IF + RF Hybrid (binary)":
        current_threshold = thresholds.get("if", 0.5)
        scaler_dict = artifacts.get("if_scalers")
        model_tag = "Isolation Forest + Random Forest"
        aux_tag = "Isolation Forest score influences RF"
    else:
        current_threshold = thresholds.get("lstm", 0.5)
        scaler_dict = artifacts.get("lstm_scalers")
        model_tag = "LSTM-AE + Random Forest"
        aux_tag = "LSTM reconstruction score influences RF"

    # --- quick stats ---
    p_min = float(np.min(prob))
    p_max = float(np.max(prob))
    p_mean = float(np.mean(prob))
    p_med = float(np.median(prob))
    above = int((prob > current_threshold).sum())

    n_total = int(len(y_true))
    n0 = int((y_true == 0).sum())
    n1 = int((y_true == 1).sum())
    avg_p_true1 = float(np.mean(prob[y_true == 1])) if n1 > 0 else np.nan

    # scaler presence (per-core dict or single global scaler e.g. IF+RF global-only)
    scaler_found = bool(
        scaler_dict is not None
        and (hasattr(scaler_dict, "transform") or (isinstance(scaler_dict, dict) and str(core_id) in scaler_dict))
    )
    scaler_cols = None
    if scaler_found:
        try:
            if hasattr(scaler_dict, "feature_names_in_"):
                scaler_cols = len(scaler_dict.feature_names_in_)
            elif isinstance(scaler_dict, dict) and str(core_id) in scaler_dict:
                scaler_cols = len(scaler_dict[str(core_id)][0])
        except Exception:
            scaler_cols = None

    # colors consistent with your timelines
    c_green = "rgb(34,139,34)"
    c_red = "rgb(220,20,60)"

    # alert volume heuristic (binary only; descriptive, not judgmental)
    alert_rate = above / max(n_total, 1)
    if alert_rate < 0.005:
        alert_band = "Very low alert volume"
        band_icon = "remove_circle"
    elif alert_rate < 0.02:
        alert_band = "Low alert volume"
        band_icon = "south"
    elif alert_rate < 0.10:
        alert_band = "Moderate alert volume"
        band_icon = "drag_handle"
    elif alert_rate < 0.30:
        alert_band = "High alert volume"
        band_icon = "north"
    else:
        alert_band = "Very high alert volume"
        band_icon = "warning"

    # scaler / stats text for summary table
    avg_p_true1_txt = f"{avg_p_true1:.1%}" if np.isfinite(avg_p_true1) else "—"
    scaler_txt = ("Global scaler found" if scaler_dict is not None and hasattr(scaler_dict, "transform") else "Per-core scaler found") if scaler_found else "No scaler"
    scaler_icon = "check_circle" if scaler_found else "error"
    scaler_bg = "rgba(34,139,34,0.10)" if scaler_found else "rgba(220,20,60,0.08)"

    # --- Recent alerts (10 most recent, for left column) ---
    recent_alerts: list[tuple[pd.Timestamp | None, float]] = []
    if df_used is not None and "timestamp" in df_used.columns and len(df_used) > 0 and len(prob) > 0:
        n_align = min(len(df_used), len(prob))
        ts_series = pd.to_datetime(df_used["timestamp"].iloc[:n_align], errors="coerce")
        alert_mask = np.asarray(prob)[:n_align] >= current_threshold
        for i in np.where(alert_mask)[0]:
            ts = ts_series.iloc[i] if pd.notna(ts_series.iloc[i]) else None
            recent_alerts.append((ts, float(prob[i])))
        recent_alerts.sort(key=lambda x: (x[0] or pd.Timestamp.min), reverse=True)
        recent_alerts = recent_alerts[:10]

    # --- UI: two columns aligned at top with same row height; prob dist full width below ---
    DIAG_TABLE_MIN_HEIGHT = "280px"
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:8px; font-weight:700; margin-bottom:8px;">
                <span class="material-symbols-outlined" style="font-size:18px; vertical-align:-4px; margin-right:6px;">warning</span>
                Recent alerts
            </div>
            <div style="font-size:12px; color:#64748b; margin-bottom:10px;">
                Last 10 timestamps where risk exceeded the alert threshold.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.space("small")
        if not recent_alerts:
            st.markdown(
                f'<div style="min-height:{DIAG_TABLE_MIN_HEIGHT}; display:flex; align-items:flex-start; padding:14px; background:rgba(0,0,0,0.03); border-radius:10px; border:1px solid rgba(0,0,0,0.06); font-size:13px; color:#64748b;">No alerts in this period.</div>',
                unsafe_allow_html=True,
            )
        else:
            rows_html = []
            for ts, p in recent_alerts:
                ts_str = ts.strftime("%Y-%m-%d %H:%M") if ts is not None and pd.notna(ts) else "—"
                p_str = f"{p:.1%}"
                rows_html.append(
                    f'<tr><td class="diag-alerts-when" style="padding:8px 10px; font-size:12px; color:#334155;">{html.escape(ts_str)}</td>'
                    f'<td class="diag-alerts-pct" style="padding:8px 10px; font-size:12px; font-weight:600; color:#dc2626;">{html.escape(p_str)}</td></tr>'
                )
            st.markdown(
                f'<div style="min-height:{DIAG_TABLE_MIN_HEIGHT}; overflow:auto; border-radius:10px; border:1px solid rgba(0,0,0,0.08); background:#fff;">'
                '<table style="width:100%; border-collapse:collapse; font-size:12px;">'
                '<thead><tr style="background:rgba(0,0,0,0.04);">'
                '<th style="padding:8px 10px; text-align:left; font-weight:600; color:#64748b;">When</th>'
                '<th style="padding:8px 10px; text-align:right; font-weight:600; color:#64748b;">Risk %</th></tr></thead>'
                f"<tbody>{''.join(rows_html)}</tbody></table></div>",
                unsafe_allow_html=True,
            )

    with col_right:
        st.markdown(
            f"""
        <div style="display:flex; align-items:center; gap:8px; font-weight:700; margin-bottom:8px;">
            {_mi("table_view")}Diagnostics summary
        </div>
        <div style="font-size:12px; color:#64748b; margin-bottom:10px;">
            Probability stats, label mix, threshold, and scaling for this core.
        </div>
        <div style="min-height:{DIAG_TABLE_MIN_HEIGHT}; overflow:auto; border-radius:14px; border:1px solid rgba(0,0,0,0.08); background:rgba(0,0,0,0.02);">
            <table style="width:100%; border-collapse:collapse; font-size:13px;">
            <thead>
                <tr style="text-align:left; background:rgba(0,0,0,0.04);">
                <th style="padding:10px 12px; width:34%;">Section</th>
                <th style="padding:10px 12px;">Key values</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                <td style="padding:10px 12px;">
                    {_mi("query_stats", size=16)}Probability stats
                </td>
                <td style="padding:10px 12px;">
                    Min {p_min:.1%} · Max {p_max:.1%} · Mean {p_mean:.1%} · Median {p_med:.1%}
                </td>
                </tr>
                <tr style="background:rgba(0,0,0,0.015);">
                <td style="padding:10px 12px;">
                    {_mi("sell", size=16)}Label mix
                </td>
                <td style="padding:10px 12px;">
                    Total {n_total} · Normal {n0} · Fault {n1} · Avg prob when true=1: {avg_p_true1_txt}
                </td>
                </tr>
                <tr>
                <td style="padding:10px 12px;">
                    {_mi("tune", size=16)}Threshold check
                </td>
                <td style="padding:10px 12px;">
                    Threshold {current_threshold:.0%} · Above threshold {above} · Rate {alert_rate:.1%}
                </td>
                </tr>
                <tr style="background:rgba(0,0,0,0.015);">
                <td style="padding:10px 12px;">
                    {_mi("rule_settings", size=16)}Scaling
                </td>
                <td style="padding:10px 12px;">
                    <span style="display:inline-flex; align-items:center; gap:8px; padding:4px 8px; border-radius:999px; background:{scaler_bg};">
                    {_mi(scaler_icon, size=16)}{scaler_txt}{f" · Columns: {scaler_cols}" if scaler_cols is not None else ""}
                    </span>
                </td>
                </tr>
            </tbody>
            </table>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.space("medium")
    # Pills and probability distribution full width below the two tables
    st.markdown(
        f"""
    <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:6px;">
        <div style="display:flex; align-items:center; gap:8px; font-weight:700;">
        {_mi("bug_report")}{model_tag} diagnostics
        </div>
        <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center;">
        {_pill(f"{_mi('tune', size=16)}Threshold: {current_threshold:.0%}", "rgba(0,0,0,0.04)")}
        {_pill(f"{_mi('numbers', size=16)}Above thr: {above}", "rgba(0,0,0,0.04)")}
        {_pill(f"{_mi('percent', size=16)}Rate: {alert_rate:.1%}", "rgba(0,0,0,0.04)")}
        {_pill(f"{_dot(c_green)}Normal (0): {n0}", "rgba(34,139,34,0.10)")}
        {_pill(f"{_dot(c_red)}Fault (1): {n1}", "rgba(220,20,60,0.10)")}
        {_pill(f"{_mi(band_icon, size=16)}{alert_band}", "rgba(0,0,0,0.04)")}
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.markdown(_vspace(20), unsafe_allow_html=True)
    st.markdown(
        f"""
    <div style="display:flex; align-items:center; gap:8px; font-weight:700; margin-bottom:6px;">
        {_mi("bar_chart")}Probability distribution
    </div>
    <div style="opacity:.85; font-size:13px; margin-bottom:6px;">
        Shows how confident the model was across the timeline. The dashed line is the active alert threshold.
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.space("medium")

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=prob, nbinsx=50, name="Probability"))
    fig.add_vline(
        x=current_threshold,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Threshold={current_threshold:.0%}",
    )
    fig.update_layout(
        xaxis_title="Risk level (%)",
        yaxis_title="Number of timestamps",
        xaxis_tickformat=".0%",
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

def _mi(name: str, *, size: int = 18) -> str:
    """Material icon helper."""
    return (
        f'<span class="material-symbols-outlined" '
        f'style="font-size:{size}px; vertical-align:-4px; margin-right:6px;">{name}</span>'
    )

def _pill(text: str, bg: str, fg: str = "#111", border: str = "rgba(0,0,0,0.08)") -> str:
    return (
        f'<span style="display:inline-flex; align-items:center; gap:6px; '
        f'padding:2px 10px; border-radius:999px; background:{bg}; color:{fg}; '
        f'border:1px solid {border}; font-size:12px; line-height:18px; white-space:nowrap;">{text}</span>'
    )

def _dot(color: str) -> str:
    return f'<span style="display:inline-block; width:10px; height:10px; border-radius:999px; background:{color}; margin-right:8px; vertical-align:-1px;"></span>'

def _status_icon(ok: bool) -> str:
    # No emojis. Use material icons.
    return _mi("check_circle" if ok else "cancel", size=18)

def _render_3label_breakdown(
    *,
    core_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    df_used: pd.DataFrame,
    thresholds: dict,
    artifacts: dict,
) -> None:
    """
    Compact 3-label breakdown with:
      - Same information as original
      - Colors + material icons
      - Compact table + legend
      - Local spacing (no global CSS changes)
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    binary_true = (y_true > 0).astype(int)
    binary_pred = (y_pred > 0).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        binary_true, binary_pred, average="binary", zero_division=0
    )
    pos_rate = float((binary_pred == 1).mean())

    pre_true = int((y_true == 2).sum())
    pre_pred = int((y_pred == 2).sum())
    pre_corr = int(((y_true == 2) & (y_pred == 2)).sum())
    pre_recall = (pre_corr / pre_true) if pre_true > 0 else np.nan

    fail_true = int((y_true == 1).sum())
    fail_pred = int((y_pred == 1).sum())
    fail_corr = int(((y_true == 1) & (y_pred == 1)).sum())
    fail_recall = (fail_corr / fail_true) if fail_true > 0 else np.nan

    norm_true = int((y_true == 0).sum())
    norm_pred = int((y_pred == 0).sum())

    st.markdown(
        f"""
        <div class="al-section-title" style="display:flex; align-items:center; justify-content:space-between;">
          <div>{_mi("analytics")}3-Label Performance Breakdown</div>
          <div style="display:flex; gap:8px; flex-wrap:wrap;">
            {_pill(f"{_mi('precision_manufacturing', size=16)}Early Precision: {precision:.3f}", "rgba(0,0,0,0.04)")}
            {_pill(f"{_mi('autorenew', size=16)}Early Recall: {recall:.3f}", "rgba(0,0,0,0.04)")}
            {_pill(f"{_mi('assessment', size=16)}Early F1: {f1:.3f}", "rgba(0,0,0,0.04)")}
            {_pill(f"{_mi('percent', size=16)}Pred>0 Rate: {pos_rate:.1%}", "rgba(0,0,0,0.04)")}
          </div>
        </div>
        { _vspace(20) }
        """,
        unsafe_allow_html=True,
    )

    # Critical issue block
    if pre_pred == 0:
        st.markdown(
            f"""
            <div style="
              border-radius:14px;
              padding:12px 14px;
              border:1px solid rgba(255, 99, 71, 0.35);
              background:rgba(255, 99, 71, 0.08);
            ">
              <div style="display:flex; align-items:center; gap:8px; font-weight:700;">
                {_mi("error")}CRITICAL ISSUE: Model is not predicting any Pre-Failure (2)
              </div>
              <div style="height:10px;"></div>
              <div style="line-height:1.55; opacity:.92;">
                <div style="font-weight:650; display:flex; align-items:center; gap:8px; margin-bottom:6px;">
                  {_mi("help")}Why this happens
                </div>
                <ul style="margin:0 0 12px 22px; padding:0;">
                  <li style="margin-bottom:6px;">Severe class imbalance (label=2 is very rare in training data)</li>
                  <li style="margin-bottom:6px;">Model learns to ignore the rare class to maximize overall accuracy</li>
                  <li style="margin-bottom:0;">Default RF does not penalize missing rare classes enough</li>
                </ul>
                <div style="font-weight:650; display:flex; align-items:center; gap:8px; margin:8px 0 6px;">
                  {_mi("build")}You MUST retrain with
                </div>
                <ol style="margin:0 0 12px 22px; padding:0;">
                  <li style="margin-bottom:6px;">Class weights: <code>class_weight='balanced'</code> in <code>RandomForestClassifier</code></li>
                  <li style="margin-bottom:6px;">SMOTE / oversampling for label=2</li>
                  <li style="margin-bottom:0;">Focal loss / cost-sensitive learning</li>
                </ol>
                <div style="opacity:.9;">
                  <strong>Current behavior:</strong> Model is effectively binary (0 vs 1), defeating the purpose of early warning.
                </div>
              </div>
            </div>
            { _vspace(20) }
            """,
            unsafe_allow_html=True,
        )
    else:
        # Even when no warning, still add a little separation so layout breathes.
        st.markdown(_vspace(12), unsafe_allow_html=True)

    # Colors consistent with timeline
    c_green = "rgb(34,139,34)"
    c_orange = "rgb(255,165,0)"
    c_red = "rgb(220,20,60)"

    pre_ok = (pre_pred > 0)
    pre_recall_ok = (np.isfinite(pre_recall) and pre_recall > 0)
    fail_recall_ok = (np.isfinite(fail_recall) and fail_recall > 0.5)

    pre_recall_txt = f"{pre_recall:.3f}" if np.isfinite(pre_recall) else "—"
    fail_recall_txt = f"{fail_recall:.3f}" if np.isfinite(fail_recall) else "—"

    st.markdown(
        f"""
        <div>
          <div style="display:flex; align-items:center; gap:8px; font-weight:700; margin-bottom:8px;">
            {_mi("table_view")}Detection summary
          </div>
          <div style="overflow:auto; border-radius:14px; border:1px solid rgba(0,0,0,0.08); background:rgba(0,0,0,0.02);">
            <table style="width:100%; border-collapse:separate; border-spacing:0; font-size:13px;">
              <thead>
                <tr style="text-align:left; background:rgba(0,0,0,0.04);">
                  <th style="padding:12px 12px;">Class</th>
                  <th style="padding:12px 12px;">True</th>
                  <th style="padding:12px 12px;">Pred</th>
                  <th style="padding:12px 12px;">Correct</th>
                  <th style="padding:12px 12px;">Recall</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style="padding:12px 12px;">
                    {_dot(c_orange)}<strong>Pre-Failure (2)</strong>
                    <span style="margin-left:10px; opacity:.9;">{_status_icon(pre_ok)}{("Predictions present" if pre_ok else "None predicted")}</span>
                  </td>
                  <td style="padding:12px 12px;">{pre_true}</td>
                  <td style="padding:12px 12px;">{pre_pred}</td>
                  <td style="padding:12px 12px;">{pre_corr}</td>
                  <td style="padding:12px 12px;">
                    {pre_recall_txt}
                    <span style="margin-left:10px; opacity:.9;">{_status_icon(pre_recall_ok)}{("Non-zero" if pre_recall_ok else "Zero / N/A")}</span>
                  </td>
                </tr>
                <tr style="background:rgba(0,0,0,0.015);">
                  <td style="padding:12px 12px;">
                    {_dot(c_red)}<strong>Failure (1)</strong>
                    <span style="margin-left:10px; opacity:.9;">{_status_icon(fail_recall_ok)}{("Recall > 0.5" if fail_recall_ok else "Recall ≤ 0.5 / N/A")}</span>
                  </td>
                  <td style="padding:12px 12px;">{fail_true}</td>
                  <td style="padding:12px 12px;">{fail_pred}</td>
                  <td style="padding:12px 12px;">{fail_corr}</td>
                  <td style="padding:12px 12px;">{fail_recall_txt}</td>
                </tr>
                <tr>
                  <td style="padding:12px 12px;">{_dot(c_green)}<strong>Normal (0)</strong></td>
                  <td style="padding:12px 12px;">{norm_true}</td>
                  <td style="padding:12px 12px;">{norm_pred}</td>
                  <td style="padding:12px 12px;">—</td>
                  <td style="padding:12px 12px;">—</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
        { _vspace(40) }
        """,
        unsafe_allow_html=True,
    )

    # Model confidence pills
    rf_3 = artifacts.get("rf_3")
    feats_3 = artifacts.get("feats_3")
    if rf_3 is not None and feats_3 is not None and hasattr(rf_3, "predict_proba"):
        try:
            X = align_to_model_features(rf_3, df_used, fallback_cols=feats_3)
            proba_full = rf_3.predict_proba(X)

            avg_p0 = float(proba_full[:, 0].mean())
            avg_p2 = float(proba_full[:, 1].mean()) if proba_full.shape[1] > 2 else np.nan
            avg_p1 = float(proba_full[:, 2].mean()) if proba_full.shape[1] > 2 else np.nan
            p2_bad = (np.isfinite(avg_p2) and avg_p2 < 0.10)

            st.markdown(
                f"""
                <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:6px;">
                <div style="display:flex; align-items:center; gap:8px; font-weight:700;">
                    {_mi("query_stats")}Model Confidence (average predicted probability)
                </div>
                <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center;">
                    {_pill(f"{_dot(c_green)}Prob(Normal): {avg_p0*100:.2f}%", "rgba(34,139,34,0.10)")}
                    {_pill(
                        f"{_dot(c_orange)}Prob(Pre-Failure): {avg_p2*100:.2f}%" + (f" {_mi('warning', size=16)}Low" if p2_bad else ""),
                        "rgba(255,165,0,0.12)"
                    ) if np.isfinite(avg_p2) else ""}
                    {_pill(f"{_dot(c_red)}Prob(Failure): {avg_p1*100:.2f}%", "rgba(220,20,60,0.10)") if np.isfinite(avg_p1) else ""}
                </div>
                </div>
                {_vspace(20)}
                """,
                unsafe_allow_html=True,
            )

        except Exception as e:
            st.warning(f"Could not compute model confidence: {e}")
    else:
        st.markdown(_vspace(12), unsafe_allow_html=True)

    st.space("small")
    if rf_3 is not None and feats_3 is not None and hasattr(rf_3, "predict_proba"):
            X = align_to_model_features(rf_3, df_used, fallback_cols=feats_3)
            proba_full = rf_3.predict_proba(X)

            fig = go.Figure()
            fig.add_trace(go.Histogram(x=proba_full[:, 0], name="P(Normal=0)", opacity=0.7, marker_color=c_green))
            if proba_full.shape[1] > 2:
                fig.add_trace(go.Histogram(x=proba_full[:, 1], name="P(Pre-Fail=2)", opacity=0.7, marker_color=c_orange))
                fig.add_trace(go.Histogram(x=proba_full[:, 2], name="P(Failure=1)", opacity=0.7, marker_color=c_red))

            fig.update_layout(
                title="Distribution of predicted probabilities by class",
                xaxis_title="Probability",
                yaxis_title="Count",
                barmode="overlay",
                height=330,
                margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                f"""
                <div style="margin-top:10px; line-height:1.55;">
                  <ul style="margin:0 0 0 22px;">
                    <li style="margin-bottom:6px;">If <span style="color:{c_orange}; font-weight:650;">P(Pre-Fail=2)</span> is near 0, the model rarely considers pre-failure likely.</li>
                    <li style="margin-bottom:6px;">If <span style="color:{c_green}; font-weight:650;">P(0)</span> and <span style="color:{c_red}; font-weight:650;">P(1)</span> dominate, the model is effectively binary.</li>
                    <li style="margin-bottom:0;">Retrain with class weights or targeted oversampling to increase sensitivity to class 2.</li>
                  </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

def render_anomaly_and_sensors_tab(
    *,
    model_choice: str,
    core_df_raw: pd.DataFrame,
    df_used: pd.DataFrame,
) -> None:
    """Render sensor time series and anomaly score plots."""

    cfg = ANOMALY_SENSOR_DESCRIPTIONS.get(model_choice, ANOMALY_SENSOR_DESCRIPTIONS["Baseline RF (binary)"])
    
    st.markdown(
    f"""
    <div class="al-section-header">
        <div class="al-section-title">Sensor Signals &amp; Anomaly Evidence</div>
        <div class="al-section-subtitle">
            How raw sensor behavior and learned anomaly scores support fault detection
        </div>
    </div> 
    { _vspace(20) }
    """ ,
    unsafe_allow_html=True,
)
    st.space("small")
    with st.container(border=True):
        numeric_cols = [c for c in core_df_raw.columns if c not in {"core_id", "label", "timestamp"}]
        numeric_cols = [c for c in numeric_cols if pd.api.types.is_numeric_dtype(core_df_raw[c])]
        options = numeric_cols if numeric_cols else ["No numeric columns"]
        default_sel = numeric_cols[:3] if len(numeric_cols) >= 3 else (numeric_cols if numeric_cols else [])
        st.markdown(
            '<div style="font-weight:700; opacity:.9; margin-bottom:10px;">Sensor Signals &amp; Selection</div>',
            unsafe_allow_html=True,
        )
        st.space("small")
        # Controls
        selected_sensors = st.multiselect(
            "Sensor features",
            options=options,
            label_visibility="collapsed",
            default=default_sel,
            help="Select one or more sensor features to plot below.",
        )
        overlay_sensors = st.checkbox(
            "Overlay selected sensors on one graph (different colors)",
            value=False,
            help="When enabled, all selected sensors are plotted on the same chart with a legend.",
        )

        anomaly_pred_available = model_choice.startswith("IF + RF") and "iforest_score" in df_used.columns
        overlay_anomaly_pred = False
        if anomaly_pred_available:
            overlay_anomaly_pred = st.checkbox(
                "Overlay anomaly prediction (IForest score)",
                value=True,
                help="Adds the IF + RF model anomaly score on the same time chart as the selected sensors.",
            )

        st.divider()

        # Chart area (boxed)
        with st.container(border=True):
            if selected_sensors and selected_sensors != ["No numeric columns"]:
                if overlay_sensors:
                    if len(selected_sensors) > 8:
                        st.caption("Too many sensors selected for a readable overlay; consider selecting fewer (<= 8).")

                    if overlay_anomaly_pred and anomaly_pred_available:
                        # Merge anomaly prediction onto the raw sensor frame by timestamp so x-axes line up.
                        df_overlay = core_df_raw.copy()
                        df_score = df_used[["timestamp", "iforest_score"]].copy()
                        df_score = df_score.drop_duplicates(subset=["timestamp"])
                        df_overlay = df_overlay.merge(df_score, on="timestamp", how="left")
                        df_overlay = df_overlay.rename(columns={"iforest_score": "anomaly_prediction"})

                        fig_sensor = make_subplots(specs=[[{"secondary_y": True}]])

                        for feat in selected_sensors:
                            fig_sensor.add_trace(
                                go.Scatter(
                                    x=df_overlay["timestamp"],
                                    y=df_overlay[feat],
                                    mode="lines",
                                    name=str(feat),
                                ),
                                secondary_y=False,
                            )

                        fig_sensor.add_trace(
                            go.Scatter(
                                x=df_overlay["timestamp"],
                                y=df_overlay["anomaly_prediction"],
                                mode="lines",
                                name="Anomaly prediction",
                                line=dict(width=2),
                            ),
                            secondary_y=True,
                        )

                        fig_sensor.update_layout(
                            height=320,
                            title="Selected sensors + anomaly prediction over time",
                            margin=dict(l=10, r=10, t=70, b=10),  # 👈 increase this
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="left",
                                x=0,
                            ),
                        )
                        fig_sensor.update_yaxes(title_text="Sensor value", secondary_y=False)
                        fig_sensor.update_yaxes(title_text="Anomaly prediction", secondary_y=True)
                    else:
                        fig_sensor = px.line(
                            core_df_raw,
                            x="timestamp",
                            y=selected_sensors,
                            title="Selected sensor signals over time",
                        )
                        fig_sensor.update_layout(
                            height=300,
                            margin=dict(l=10, r=10, t=70, b=10),
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="left",
                                x=0,
                            ),
                        )
                    st.plotly_chart(fig_sensor, use_container_width=True)
                else:
                    for feat in selected_sensors:
                        fig_sensor = px.line(core_df_raw, x="timestamp", y=feat, title=f"{feat} over time")
                        fig_sensor.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_sensor, use_container_width=True)
            elif numeric_cols:
                st.caption("Select one or more sensor features above to see their time series.")

    # ---- Auxiliary anomaly score plot (keep LSTM; IF is shown via optional overlay) ----
    if model_choice.startswith("LSTM-AE"):
        st.divider()
        with st.container(border=True):
            st.markdown(
                '<div style="font-weight:700; opacity:.9; margin-bottom:8px;">LSTM Anomaly Score</div>',
                unsafe_allow_html=True,
            )
            plot_scores(df_used, "lstm_ae_score", "LSTM AE Score Over Time")

    # ---- Description cards (boxed) ----
    st.divider()
    with st.container(border=True):
        render_section_card(
            cfg["sensor"]["title"],
            cfg["sensor"]["lines"],
            cfg["sensor"]["icons"],
            key="desc-sensor",
        )
        if model_choice.startswith("IF + RF") or model_choice.startswith("LSTM-AE") or model_choice.endswith("(3-label: 0/2/1)"):
            st.space("medium")
            render_section_card(
                cfg["anomaly"]["title"],
                cfg["anomaly"]["lines"],
                cfg["anomaly"]["icons"],
                key="desc-anomaly",
            )


def render_curves_tab(*, model_choice: str, y_true: np.ndarray, prob: np.ndarray | None, threshold: float | None = None) -> None:
    """Render PR/ROC curves for binary models (with explanatory cards)."""

    if prob is None or not model_choice.endswith("(binary)"):
        st.info("Curves are available only for binary models with probability outputs.")
        return

    # ---- Explanation cards (compact) ----
    with st.container(border=False, height="stretch"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
            <div class="curve-card">
            <div class="curve-title">Precision–Recall (PR)  <span class="curve-pill">Best when faults are rare</span> </div>
            <div class="curve-sub">
                Shows the tradeoff between <b>precision</b> (how many alerts are real faults)
                and <b>recall</b> (how many real faults you catch).<br><br>
                <b>Goal:</b> stay high on the curve (high precision & recall).<br><br>
            </div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown("""
            <div class="curve-card">
            <div class="curve-title">ROC <span class="curve-pill">Good for overall separability</span> </div>
            <div class="curve-sub">
                Plots <b>true positive rate</b> vs <b>false positive rate</b>.
                ROC can look “too optimistic” when faults are very rare, so PR is often more useful for alerting.<br><br>
                <b>Goal:</b> curve near the top-left.
            </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # ---- Compute curves ----
    y_bin = (y_true == 1).astype(int)
    pr_p, pr_r, pr_thr = precision_recall_curve(y_bin, prob)
    fpr, tpr, roc_thr = roc_curve(y_bin, prob)

    colL, colR = st.columns(2)

    # ---- PR chart card ----
    with colL:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pr_r, y=pr_p, mode="lines", name="PR"))

        # Optional: show current threshold point (approximate)
        if threshold is not None:
            # pr_thr has length n-1; pr_p and pr_r have length n
            idx = np.argmin(np.abs(pr_thr - threshold)) if len(pr_thr) else None
            if idx is not None:
                fig.add_trace(go.Scatter(
                    x=[pr_r[idx]], y=[pr_p[idx]],
                    mode="markers", name=f"Threshold≈{threshold:.0%}",
                    marker=dict(size=10, symbol="circle")
                ))

        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig, use_container_width=True)

    # ---- ROC chart card ----
    with colR:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))

        if threshold is not None and len(roc_thr):
            idx = np.argmin(np.abs(roc_thr - threshold))
            fig.add_trace(go.Scatter(
                x=[fpr[idx]], y=[tpr[idx]],
                mode="markers", name=f"Threshold≈{threshold:.0%}",
                marker=dict(size=10, symbol="circle")
            ))

        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

