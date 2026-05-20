import numpy as np
import streamlit as st

MODEL_LABELS = {
    "Baseline RF (binary)": "Baseline Random Forest (Binary)",
    "IF + RF Hybrid (binary)": "Isolation Forest + Random Forest (Binary)",
    "LSTM-AE + RF Hybrid (binary)": "LSTM Autoencoder + Random Forest (Binary)",
    "IF + RF Hybrid (3-label: 0/2/1)": "Isolation Forest + Random Forest (3‑Class)",
}

def render_core_explorer_tab(
    *,
    selected_core: str,
    core_df_raw,
    core_df_raw_3label,
    core_df_model,
    core_df_model_3label,
    artifacts,
    thresholds: dict,
    rolling: int,
    seq_len: int,
    fault_type: str,
):
    st.subheader(f"Core Explorer — {selected_core}")

    model_options = [
        "Baseline RF (binary)",
        "IF + RF Hybrid (binary)",
        "LSTM-AE + RF Hybrid (binary)",
        "IF + RF Hybrid (3-label: 0/2/1)",
    ]
    model_choice = st.selectbox(
        "Choose model for this core",
        model_options,
        index=1,
        format_func=lambda x: MODEL_LABELS.get(x, x),
    )

    # --- Run inference (single path; meta defines behavior) ---
    df_used, y_pred, prob, err, meta = run_model(
        model_choice=model_choice,
        core_id=str(selected_core),
        core_df_model=core_df_model,
        core_df_model_3label=core_df_model_3label,
        artifacts=artifacts,
        thresholds=thresholds,
        rolling=rolling,
        seq_len=int(seq_len),
    )

    # Soft failure UX: no giant error wall unless we truly must stop
    if err or meta is None or df_used is None:
        st.markdown(
            """
            <div class="al-soft-card al-soft-warn">
              <div style="font-weight:600;">Model run incomplete</div>
              <div style="opacity:.85; margin-top:4px;">
                We couldn’t produce a full prediction output for this selection.
                Open <strong>Diagnostics</strong> for details.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        # Still allow user to navigate tabs; don’t hard-stop here
        return model_choice, None, None, None, None, None

    report_labels = meta["report_labels"]
    report_names  = meta["report_names"]
    title         = meta["title"]
    is_3label      = meta["is_3label"]

    # Choose correct ground truth
    y_true = (core_df_raw_3label["label"].values if is_3label else core_df_raw["label"].values)

    # Active threshold for the model currently shown (for timeline overlay)
    active_thr = thresholds["3label"] if is_3label else (
        thresholds["if"] if model_choice.startswith("IF") else
        thresholds["lstm"] if model_choice.startswith("LSTM") else
        thresholds["baseline"]
    )

    # --- Top context row (your styling) ---
    render_context_row(
        fault_type=fault_type,
        threshold=active_thr,
        rolling=rolling,
        start_ts=df_used["timestamp"].min(),
        end_ts=df_used["timestamp"].max(),
    )

    st.space("small")

    # --- Main layout: KPIs left, timeline right ---
    left, right = st.columns([1, 5], vertical_alignment="top")
    with left:
        render_quick_kpis(
            model_choice=model_choice,
            core_id=str(selected_core),
            y_true=y_true,
            y_pred=y_pred,
            prob=prob,
            report_labels=report_labels,
            report_names=report_names,
            thresholds=thresholds,
            artifacts=artifacts,
            df_used=df_used,
        )

        # Optional: a *soft* status line (NOT a big error block)
        status = compute_soft_status(is_3label=is_3label, y_true=y_true, y_pred=y_pred, prob=prob)
        render_soft_status(status)

    with right:
        with st.container(border=True):
            plot_timeline(
                df_used,
                y_true,
                y_pred,
                prob,
                title=title.replace(model_choice, MODEL_LABELS.get(model_choice, model_choice), 1),
                is_3label=is_3label,
                threshold=active_thr,
            )
            st.markdown(
                """<div class="al-soft-note" style="text-align:right;">
                Tip: Hover for exact timestamps and values.
                </div>""",
                unsafe_allow_html=True,
            )

        st.space("xxsmall")
        render_model_interpretation_card(model_choice)

    return model_choice, df_used, y_true, y_pred, prob, meta


def compute_soft_status(*, is_3label: bool, y_true, y_pred, prob):
    """Return a small dict describing issues without yelling at the user."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    status = {"level": "ok", "items": []}

    if len(y_true) == 0 or len(y_pred) == 0:
        status["level"] = "warn"
        status["items"].append(("No data", "This core has no rows after preprocessing."))
        return status

    if is_3label:
        true_2 = int((y_true == 2).sum())
        pred_2 = int((y_pred == 2).sum())
        if true_2 > 0 and pred_2 == 0:
            status["level"] = "warn"
            status["items"].append(("No early warnings", "Model predicted 0 pre-failure points (label=2)."))
    else:
        pred_pos = float((y_pred == 1).mean())
        if pred_pos == 0.0:
            status["level"] = "warn"
            status["items"].append(("No alerts", "Model produced 0 positive predictions at current threshold."))

    if prob is None:
        status["level"] = "warn" if status["level"] == "ok" else status["level"]
        status["items"].append(("No probability", "This run did not return a probability/score series."))

    return status


def render_soft_status(status: dict):
    if not status["items"]:
        st.markdown(
            """<div class="al-soft-card al-soft-ok"><strong>Status:</strong> Looks good.</div>""",
            unsafe_allow_html=True,
        )
        return

    cls = "al-soft-warn" if status["level"] == "warn" else "al-soft-ok"
    lines = "".join([f"<li><strong>{k}:</strong> {v}</li>" for k, v in status["items"]])
    st.markdown(
        f"""
        <div class="al-soft-card {cls}">
          <div style="font-weight:600;">Status</div>
          <ul style="margin:.35rem 0 0 1.1rem; opacity:.9;">{lines}</ul>
          <div style="opacity:.75; margin-top:.35rem;">See Diagnostics for details.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
