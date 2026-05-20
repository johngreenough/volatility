# ============================================================
# AI RECOMMENDATION (RAG over fault knowledge base)
# ============================================================
# Pipeline (mirrors the monolithic dashboard's Tab 5):
#   1. Run IF + RF Hybrid (binary) on the selected core to get per-row probability.
#   2. User picks a flagged point.
#   3. extract_signal() builds a SHAP-attribution signal for the flagged row.
#   4. retrieve() pulls top-k fault docs from the persistent Chroma index.
#   5. recommend() calls the LLM (default: ollama:hermes3:8b, local) with the
#      fault docs and forces a structured JSON output via JSON-schema-constrained
#      decoding.
# ============================================================
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from layouts.sidebar import setup_layout
setup_layout()

sys.path.append(str(Path(__file__).resolve().parents[1]))

from lib import DEFAULT_ARTIFACTS, ensure_artifacts_session_defaults, preprocess_hvac_mode
from modules.data_utils import load_core_ids, load_core_data
from modules.inference import load_artifacts_for_model, run_model
from modules.recommender import (
    DEFAULT_INDEX_DIR,
    build_index,
    extract_signal,
    kb_fingerprint,
    load_kb,
    recommend,
    retrieve,
)

# ============================================================
# DEFAULTS / SESSION
# ============================================================
ensure_artifacts_session_defaults()
parquet_path = st.session_state.get("data_path", "data/final_df_2.parquet")
art_dir = (st.session_state.get("artifacts_dir", "artifacts") or "artifacts").strip() or "artifacts"
if art_dir == ".":
    art_dir = "artifacts"

config = st.session_state.get("artifacts_config", {})

# Recommender always uses the IF + RF Hybrid (binary) model as the source of
# flagged points. The other model families don't add value for fault triage.
SOURCE_MODEL = "IF + RF Hybrid (binary)"
DEFAULT_THRESHOLD = 0.55
DEFAULT_TOP_K = 4
DEFAULT_LLM = "ollama:hermes3:8b"

URGENCY_COLOR = {
    "low - monitor": "🟢",
    "medium - schedule within 2 weeks": "🟡",
    "high - schedule within 1 week": "🟠",
    "critical - dispatch now": "🔴",
}


# ============================================================
# CACHED HELPERS
# ============================================================
@st.cache_resource(show_spinner="Loading KB index…")
def get_kb_collection(kb_dir: str, index_dir: str, fingerprint: str):
    return build_index(kb_dir=kb_dir, index_dir=index_dir)


@st.cache_data(show_spinner=False)
def cached_kb_docs(kb_dir: str, fingerprint: str):
    return load_kb(kb_dir)


@st.cache_resource(show_spinner="Building SHAP explainer…")
def _get_shap_explainer(_model):
    """Cache the TreeExplainer per model object — construction is the slow part."""
    import shap
    return shap.TreeExplainer(_model)


@st.cache_data(show_spinner="Calling LLM…", ttl=60 * 60)
def cached_recommendation(
    signal_json: str,
    retrieved_sources: tuple,
    kb_dir: str,
    fingerprint: str,
    model: str,
):
    from modules.recommender import AlertSignal, FeatureContribution

    raw = json.loads(signal_json)
    contribs = [FeatureContribution(**d) for d in raw.pop("contributing_features", [])]
    signal = AlertSignal(contributing_features=contribs, **raw)

    kb = load_kb(kb_dir)
    chosen = [d for d in kb if d.path.name in retrieved_sources]
    return recommend(signal, chosen, model=model)


# ============================================================
# UI
# ============================================================
st.title("🤖 AI Recommendation")
st.caption(
    "SHAP attributions from the IF+RF model → hybrid Chroma retrieval (semantic + symptom-tag prior) → "
    "local LLM with JSON-schema-constrained output."
)

# ---- Core selection ------------------------------------------------
core_ids_sorted = None
if st.session_state.get("dataframe") is not None and "core_id" in st.session_state["dataframe"].columns:
    core_ids_sorted = sorted(st.session_state["dataframe"]["core_id"].astype(str).unique().tolist())
else:
    core_ids_sorted = load_core_ids(parquet_path)

if not core_ids_sorted:
    st.warning("No data loaded. Go to **Configuration** to load a dataset.")
    st.stop()

last_core = st.session_state.get("core_dashboard_last_core") or core_ids_sorted[0]
if last_core not in core_ids_sorted:
    last_core = core_ids_sorted[0]
selected_core = st.selectbox(
    "Core",
    core_ids_sorted,
    index=core_ids_sorted.index(last_core),
    key="ai_rec_core",
)

# ---- Settings ------------------------------------------------------
with st.expander("⚙️ Settings", expanded=False):
    col_a, col_b = st.columns(2)
    with col_a:
        kb_dir = st.text_input("KB folder", value="knowledge_base", key="ai_rec_kb_dir")
        index_dir = st.text_input("Chroma index folder", value=DEFAULT_INDEX_DIR, key="ai_rec_index_dir")
    with col_b:
        threshold_if = st.slider(
            "Decision threshold (flagging)",
            0.05, 0.99, float(st.session_state.get("settings_applied", {}).get("threshold_if", DEFAULT_THRESHOLD)),
            0.01, key="ai_rec_threshold",
        )
        top_k = st.slider("Top-k KB chunks", 2, 8, DEFAULT_TOP_K, 1, key="ai_rec_top_k")
        rolling = st.slider("Rolling smoothing (points)", 1, 200,
                            int(st.session_state.get("settings_applied", {}).get("rolling", 1)), 1,
                            key="ai_rec_rolling")

st.caption(f"LLM: `{DEFAULT_LLM}` (local via Ollama — needs `ollama pull hermes3:8b`)")

if st.button("🔄 Rebuild KB index", help="Force re-embedding of all KB docs"):
    with st.spinner("Rebuilding index…"):
        build_index(kb_dir=kb_dir, index_dir=index_dir, rebuild=True)
        st.cache_resource.clear()
    st.success("Index rebuilt.")

# ---- KB index ------------------------------------------------------
if not os.path.isdir(kb_dir):
    st.error(f"KB folder not found: `{kb_dir}`")
    st.stop()
fp = kb_fingerprint(kb_dir)
try:
    collection = get_kb_collection(kb_dir, index_dir, fp)
    st.caption(f"📚 Indexed chunks: **{collection.count()}** · KB fingerprint: `{fp[:8]}`")
except Exception as e:
    st.error(f"Could not load Chroma index: {e}")
    st.stop()

# ---- Load data + run IF+RF inference -------------------------------
core_df_raw, core_df_raw_3label = load_core_data(parquet_path, str(selected_core))
if core_df_raw is None or len(core_df_raw) == 0:
    st.error(f"No data for core `{selected_core}`.")
    st.stop()

core_df_model = preprocess_hvac_mode(core_df_raw)
core_df_model_3label = preprocess_hvac_mode(core_df_raw_3label) if core_df_raw_3label is not None else core_df_model

try:
    artifacts = load_artifacts_for_model(art_dir, config, SOURCE_MODEL)
except Exception as e:
    st.error(f"Could not load IF+RF artifacts: {e}")
    st.stop()

thresholds = {
    "baseline": threshold_if,
    "if": threshold_if,
    "lstm": threshold_if,
    "3label": threshold_if,
}

df_used_rag, y_pred_rag, prob_rag, err_rag, _meta = run_model(
    model_choice=SOURCE_MODEL,
    core_id=str(selected_core),
    core_df_model=core_df_model,
    core_df_model_3label=core_df_model_3label,
    artifacts=artifacts,
    thresholds=thresholds,
    rolling=int(rolling),
    seq_len=int(config.get("seq_len", DEFAULT_ARTIFACTS.seq_len)),
)
if err_rag:
    st.error(err_rag)
    st.stop()

iforest_for_signal = (
    df_used_rag["iforest_score"].values
    if df_used_rag is not None and "iforest_score" in df_used_rag.columns
    else None
)

prob_arr = np.asarray(prob_rag) if prob_rag is not None else None
flagged_mask = prob_arr > threshold_if if prob_arr is not None else None
flagged_idxs = np.where(flagged_mask)[0] if flagged_mask is not None else np.array([])

# ---- Pick a flagged point ------------------------------------------
st.markdown("### Pick a flagged point")

if len(flagged_idxs) > 0:
    order = flagged_idxs[np.argsort(-prob_arr[flagged_idxs])]
    top_show = order[:50]

    ts_col = core_df_raw["timestamp"].values
    options = [
        f"#{int(i)}  ·  {pd.to_datetime(ts_col[i]).strftime('%Y-%m-%d %H:%M')}  ·  prob={prob_arr[i]:.3f}"
        for i in top_show
    ]
    choice = st.selectbox(
        f"Flagged points ({len(flagged_idxs)} total, showing top {len(top_show)} by probability)",
        options,
        index=0,
        key="ai_rec_flagged_choice",
    )
    chosen_idx = int(choice.split("#")[1].split(" ")[0])
else:
    st.info("No points above the current threshold for this core — pick any row manually.")
    chosen_idx = st.number_input(
        "Row index",
        min_value=0,
        max_value=max(0, len(core_df_raw) - 1),
        value=int(min(500, len(core_df_raw) - 1)),
        step=1,
        key="ai_rec_manual_idx",
    )

chosen_prob = float(prob_arr[chosen_idx]) if prob_arr is not None else None
chosen_pred = int(y_pred_rag[chosen_idx]) if y_pred_rag is not None else 1
chosen_if = float(iforest_for_signal[chosen_idx]) if iforest_for_signal is not None else None

# ---- Extract signal (SHAP attributions for the flagged row) --------
rf_model = artifacts.get("rf_if")
if rf_model is None or df_used_rag is None:
    st.error("IF+RF model or scored dataframe missing; cannot compute SHAP attributions.")
    st.stop()

shap_explainer = _get_shap_explainer(rf_model)

signal = extract_signal(
    core_df_raw,
    df_with_scores=df_used_rag,
    flagged_idx=chosen_idx,
    model=rf_model,
    predicted_label=chosen_pred,
    probability=chosen_prob,
    iforest_score=chosen_if,
    explainer=shap_explainer,
)

with st.expander("Signal sent to the LLM (raw)", expanded=False):
    st.code(signal.to_prompt_json(), language="json")

# ---- Retrieve (deterministic; cheap) -------------------------------
kb = cached_kb_docs(kb_dir, fp)
retrieved = retrieve(signal, kb, collection=collection, top_k=int(top_k))

if not retrieved:
    st.warning("No KB chunks matched this signal. The LLM will respond with low confidence.")
else:
    st.caption("Retrieved KB docs: " + " · ".join(f"`{d.path.name}`" for d in retrieved))

# ---- Recommendation (cached LLM call) ------------------------------
rec_key = f"ai_rec::{selected_core}::{chosen_idx}::{DEFAULT_LLM}"

if st.button("🧠 Get holistic recommendation", type="primary"):
    try:
        rec_val = cached_recommendation(
            signal.to_prompt_json(),
            tuple(d.path.name for d in retrieved),
            kb_dir,
            fp,
            DEFAULT_LLM,
        )
        st.session_state[rec_key] = rec_val
    except Exception as e:
        st.error(f"LLM call failed: {e}")

rec = st.session_state.get(rec_key)
if not rec:
    st.info("Click **Get holistic recommendation** to call the LLM. Results are cached by signal content + KB fingerprint.")
    st.stop()

# ---- Render --------------------------------------------------------
st.markdown("---")
urgency = rec.get("urgency", "")
badge = URGENCY_COLOR.get(urgency, "⚪")
worth = rec.get("worth_investigating", False)

head_a, head_b, head_c = st.columns([2, 1, 1])
head_a.markdown(f"### {badge} {urgency.upper() or 'UNKNOWN URGENCY'}")
head_b.metric("Worth investigating", "Yes" if worth else "No")
head_c.metric("Model confidence", rec.get("confidence", "?").title())

st.markdown(f"#### Likely fault: **{rec.get('likely_fault', '—')}**")
diffs = rec.get("differential_faults") or []
if diffs:
    st.markdown("**Differential diagnosis:** " + " · ".join(diffs))

st.markdown("#### Why")
st.write(rec.get("reasoning", ""))

if rec.get("what_to_check_first"):
    st.markdown("#### 🔎 What to check first")
    st.success(rec["what_to_check_first"])

col_fix, col_tools = st.columns(2)
with col_fix:
    st.markdown("#### 🛠 Common fixes")
    for f in rec.get("common_fixes", []):
        st.markdown(f"- {f}")
with col_tools:
    st.markdown("#### 🧰 Tools required")
    for t in rec.get("tools_required", []):
        st.markdown(f"- {t}")

foot_a, foot_b = st.columns(2)
if rec.get("estimated_repair_time_hours") is not None:
    foot_a.metric("Estimated repair time (hrs)", f"{rec['estimated_repair_time_hours']:.1f}")
cites = rec.get("citations") or []
if cites:
    foot_b.markdown("**Citations:** " + " · ".join(f"`{c}`" for c in cites))

with st.expander("Retrieved KB chunks (full body)", expanded=False):
    for d in retrieved:
        st.markdown(f"##### `{d.path.name}` — {d.fault}")
        st.markdown(d.body)
        st.markdown("---")
