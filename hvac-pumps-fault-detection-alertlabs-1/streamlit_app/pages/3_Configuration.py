from pathlib import Path
import os
import sys
import streamlit as st

from layouts.sidebar import setup_layout
setup_layout()

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib import DEFAULT_ARTIFACTS, default_artifacts_config_dict, load_dataframe
from modules.inject_css import inject_css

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
st.markdown('<div id="al-config-page" style="display:none;position:absolute;"></div>', unsafe_allow_html=True)

st.set_page_config(page_title="Configuration", layout="wide")

# Title row with tip popover (orange-accented title)
tit_col1, tit_col2 = st.columns([10, 1], width="stretch")
with tit_col1:
    st.markdown('<h1 class="al-config-title"><span class="material-symbols-outlined al-icon-title">settings</span>Configuration</h1>', unsafe_allow_html=True)
    st.space("small")
    st.caption("Set Your Data Source And Model Artifact Paths.")
    st.space("small")
with tit_col2:
    st.markdown(
        """
        <style>
        /* right-align wrapper */
        .al-config-tip-wrap {
            width: 100%;
            text-align: right;
            margin-top: 4px;
        }

        /* keep the details inline so text-align works */
        .al-config-info-tip {
            display: inline-block;
            position: relative;
        }

        /* clean summary button */
        .al-config-info-tip summary {
            list-style: none;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            padding: 6px;
        }
        .al-config-info-tip summary::-webkit-details-marker { display: none; }

        /* optional hover */
        .al-config-info-tip summary:hover {
            background: rgba(0,0,0,0.06);
        }

        /* icon style */
        .al-info-icon {
            font-variation-settings: 'FILL' 0,'wght' 500,'GRAD' 0,'opsz' 20;
            font-size: 20px;
            line-height: 1;
            color: rgba(11, 31, 59, 0.65);
        }

        /* tooltip */
        .al-config-info-tip-text {
            position: absolute;
            right: 0;
            top: 34px;
            width: 280px;
            text-align: left;
            background: white;
            border: 1px solid rgba(0,0,0,0.12);
            border-radius: 12px;
            padding: 10px 12px;
            box-shadow: 0 10px 24px rgba(0,0,0,0.10);
            color: rgba(11, 31, 59, 0.85);
            font-size: 12px;
            line-height: 1.35;
            z-index: 9999;
        }
        </style>

        <div class="al-config-tip-wrap">
        <details class="al-config-info-tip">
            <summary>
            <span class="material-symbols-outlined al-info-icon">info</span>
            </summary>
            <div class="al-config-info-tip-text">
            Set <strong>Artifacts Folder</strong> to the directory that contains your model files (.joblib). Use <strong>Save Artifacts Folder</strong> to apply a new path without changing any model paths. Per-model paths below are relative to this folder unless you enter an absolute path.
            </div>
        </details>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Ensure we have a full artifacts config (merge saved with defaults)
def _default_cfg():
    return default_artifacts_config_dict()

if "artifacts_config" not in st.session_state:
    st.session_state["artifacts_config"] = _default_cfg()
else:
    for k, v in _default_cfg().items():
        if k not in st.session_state["artifacts_config"]:
            st.session_state["artifacts_config"][k] = v

saved_cfg = st.session_state["artifacts_config"]

# Resolve artifacts folder for validation (same logic as inference: cwd, then project root)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]  # streamlit_app/pages/this_file -> project root

def _artifacts_folder_resolved(folder: str) -> str | None:
    """Return absolute path if folder exists (cwd or project root), else None."""
    if not (folder or "").strip():
        return None
    folder = folder.strip()
    if os.path.isdir(folder):
        return os.path.abspath(folder)
    from_root = _PROJECT_ROOT / folder
    if from_root.is_dir():
        return str(from_root.resolve())
    return None

def _model_file_exists(art_dir: str, fname: str) -> bool:
    """Check if a model file path exists (same resolution as inference._path_in_dir)."""
    if not (fname or "").strip():
        return False
    p = os.path.join(art_dir, fname)
    if os.path.isfile(p):
        return True
    parts = fname.replace("\\", "/").split("/")
    p_from_root = (_PROJECT_ROOT / art_dir).joinpath(*parts)
    if p_from_root.is_file():
        return True
    p_direct = _PROJECT_ROOT.joinpath(*parts)
    if p_direct.is_file():
        return True
    # LSTM files often live in art_dir/lstm_hybrid/ (e.g. artifacts/lstm_hybrid/lstm_ae_models.joblib)
    lstm_names = ("lstm_ae_models.joblib", "rf_hybrid_best_recall_1.joblib", "rf_feature_columns_1.joblib", "rf_core_scalers_1.joblib")
    if parts[-1] in lstm_names:
        p_hybrid_under = (_PROJECT_ROOT / art_dir / "lstm_hybrid" / parts[-1]) if not os.path.isabs(art_dir) else Path(art_dir) / "lstm_hybrid" / parts[-1]
        if p_hybrid_under.is_file():
            return True
        p_hybrid_root = _PROJECT_ROOT / "lstm_hybrid" / parts[-1]
        if p_hybrid_root.is_file():
            return True
    return False

def _model_paths_verified(art_dir: str, config: dict, path_keys: list[str]) -> bool:
    """Return True only if artifacts folder exists and all given config paths resolve to existing files."""
    if _artifacts_folder_resolved(art_dir) is None:
        return False
    for key in path_keys:
        fname = (config.get(key) or "").strip()
        if fname and not _model_file_exists(art_dir, fname):
            return False
    return True

# ------------------------------
# 1. Data Source (outline)
# ------------------------------
with st.expander("**Data Source**", expanded=True):
    st.markdown('<span class="material-symbols-outlined al-icon-sm" style="vertical-align:middle;margin-right:6px;">upload_file</span> Set your data file or path below, then click **Load Data**.', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Data source**")
    uploaded = st.file_uploader("Upload CSV or Parquet", type=["csv", "parquet"], key="config_upload")
    path_input = st.text_input(
        "Or provide a local path",
        value=st.session_state.get("data_path", "data/final_df_2.parquet"),
        key="config_data_path",
    )
    if st.button("Load Data", key="config_load_data", use_container_width=True):
        df = load_dataframe(uploaded, path_input)
        if df is None:
            st.error("Could not load data. Check file type or path.")
        else:
            st.session_state["dataframe"] = df
            st.session_state["data_path"] = path_input
            st.success(f"Loaded data with {len(df):,} rows and {len(df.columns)} columns.")

# Space between Data Source and Model Artifacts
st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)

# ------------------------------
# 2. Model Artifacts (outline)
# ------------------------------
with st.expander("**Model Artifacts**", expanded=True):
    st.markdown(
        '<span class="material-symbols-outlined al-icon-sm" style="vertical-align:middle;margin-right:6px;">folder</span> '
        'Set the **artifacts folder** (where all model files live), then optionally override per-model paths below. '
        'Paths can be relative to this folder or absolute.',
        unsafe_allow_html=True,
    )
    art_dir = st.text_input(
        "Artifacts Folder",
        value=st.session_state.get("artifacts_dir", "artifacts"),
        key="config_artifacts_dir",
        help="Root folder containing your .joblib model files. Use a path relative to the project (e.g. 'artifacts') or an absolute path (e.g. /path/to/my_models).",
    )
    if st.button("Save Artifacts Folder", key="save_artifacts_folder", use_container_width=True):
        new_dir = (st.session_state.get("config_artifacts_dir") or "").strip() or "artifacts"
        resolved = _artifacts_folder_resolved(new_dir)
        st.session_state["artifacts_dir"] = new_dir
        if resolved:
            st.success(f"Artifacts folder found and saved: **{new_dir}** → `{resolved}`")
        else:
            st.warning(f"Folder path saved as **{new_dir}**, but this path was not found. Check the path and try again.")
        st.rerun()

    # Feedback: does the current artifacts folder exist?
    current_art = (st.session_state.get("config_artifacts_dir") or art_dir or "").strip() or "artifacts"
    resolved_path = _artifacts_folder_resolved(current_art)
    if resolved_path:
        st.success(f"✓ Artifacts folder found")
    else:
        st.error(f"Artifacts folder not found: **{current_art}**. Enter a valid path and click **Save Artifacts Folder**.")

    st.markdown("---")
    st.markdown("**Choose Model To Configure**")
    st.caption("Per-model paths below are **under** the artifacts folder above (e.g. `baseline/rf_best_recall.joblib`).")
    MODEL_OPTIONS = [
        "Baseline Random Forest (Binary)",
        "Isolation Forest + Random Forest (Binary)",
        "LSTM Autoencoder + Random Forest (Binary)",
        "Isolation Forest + Random Forest (3-Class)",
    ]
    selected_model = st.selectbox(
        "Configure Model",
        options=MODEL_OPTIONS,
        key="config_model_select",
        help="Select a model type, fill in its paths below, then save. Switch to another model to configure it.",
        label_visibility="collapsed",
    )
    st.markdown("---")

    def cfg(key: str, default: str):
        v = saved_cfg.get(key, default)
        return v if key != "seq_len" else int(v)

    if selected_model == "Baseline Random Forest (Binary)":
        st.markdown("**Paths for Baseline Random Forest (Binary)**")
        st.caption("Paths under the artifacts folder above (e.g. `baseline/rf_best_recall.joblib`).")
        p1 = st.text_input("Baseline Model Path", value=cfg("rf_baseline_path", DEFAULT_ARTIFACTS.rf_baseline_path), key="cfg_rf_baseline_path")
        p2 = st.text_input("Baseline Features Path", value=cfg("rf_baseline_feats_path", DEFAULT_ARTIFACTS.rf_baseline_feats_path), key="cfg_rf_baseline_feats_path")
        p3 = st.text_input("Baseline Core Scalers Path", value=cfg("rf_baseline_scalers_path", DEFAULT_ARTIFACTS.rf_baseline_scalers_path), key="cfg_rf_baseline_scalers_path")
        if st.button("Save This Model's Paths", key="save_baseline", use_container_width=True):
            st.session_state["artifacts_config"]["rf_baseline_path"] = st.session_state.get("cfg_rf_baseline_path", p1)
            st.session_state["artifacts_config"]["rf_baseline_feats_path"] = st.session_state.get("cfg_rf_baseline_feats_path", p2)
            st.session_state["artifacts_config"]["rf_baseline_scalers_path"] = st.session_state.get("cfg_rf_baseline_scalers_path", p3)
            st.session_state["artifacts_dir"] = st.session_state.get("config_artifacts_dir", art_dir)
            st.session_state["config_last_saved_model"] = selected_model
            _art = (st.session_state.get("config_artifacts_dir") or art_dir or "").strip() or "artifacts"
            st.session_state["config_last_saved_ok"] = _model_paths_verified(
                _art, st.session_state["artifacts_config"],
                ["rf_baseline_path", "rf_baseline_feats_path", "rf_baseline_scalers_path"],
            )
            st.rerun()
        if st.session_state.get("config_last_saved_model") == selected_model:
            if st.session_state.get("config_last_saved_ok", False):
                st.success(f"{selected_model} saved and verified (files found).")
            else:
                st.warning("Paths saved, but one or more files were not found. Check the artifacts folder and paths above.")

    elif selected_model == "Isolation Forest + Random Forest (Binary)":
        st.markdown("**Paths for Isolation Forest + Random Forest (Binary)**")
        st.caption("Paths under the artifacts folder above.")
        p1 = st.text_input("IF+RF Model Path", value=cfg("rf_if_path", DEFAULT_ARTIFACTS.rf_if_path), key="cfg_rf_if_path")
        p2 = st.text_input("IF Models Path", value=cfg("iforest_models_path", DEFAULT_ARTIFACTS.iforest_models_path), key="cfg_iforest_models_path")
        p3 = st.text_input("IF+RF Features Path", value=cfg("rf_if_feats_path", DEFAULT_ARTIFACTS.rf_if_feats_path), key="cfg_rf_if_feats_path")
        p4 = st.text_input("IF+RF Core Scalers Path", value=cfg("rf_if_scalers_path", DEFAULT_ARTIFACTS.rf_if_scalers_path), key="cfg_rf_if_scalers_path")

        if st.button("Save This Model's Paths", key="save_if", use_container_width=True):
            st.session_state["artifacts_config"]["rf_if_path"] = st.session_state.get("cfg_rf_if_path", p1)
            st.session_state["artifacts_config"]["iforest_models_path"] = st.session_state.get("cfg_iforest_models_path", p2)
            st.session_state["artifacts_config"]["rf_if_feats_path"] = st.session_state.get("cfg_rf_if_feats_path", p3)
            st.session_state["artifacts_config"]["rf_if_scalers_path"] = st.session_state.get("cfg_rf_if_scalers_path", p4)
            st.session_state["artifacts_dir"] = st.session_state.get("config_artifacts_dir", art_dir)
            st.session_state["config_last_saved_model"] = selected_model
            _art = (st.session_state.get("config_artifacts_dir") or art_dir or "").strip() or "artifacts"
            st.session_state["config_last_saved_ok"] = _model_paths_verified(
                _art, st.session_state["artifacts_config"],
                ["rf_if_path", "iforest_models_path", "rf_if_feats_path", "rf_if_scalers_path"],
            )
            st.rerun()
        if st.session_state.get("config_last_saved_model") == selected_model:
            if st.session_state.get("config_last_saved_ok", False):
                st.success(f"{selected_model} saved and verified (files found).")
            else:
                st.warning("Paths saved, but one or more files were not found. Check the artifacts folder and paths above.")

    elif selected_model == "LSTM Autoencoder + Random Forest (Binary)":
        st.markdown("**Paths for LSTM Autoencoder + Random Forest (Binary)**")
        st.caption("Paths under the artifacts folder above.")
        p1 = st.text_input("LSTM+RF Model Path", value=cfg("rf_lstm_path", DEFAULT_ARTIFACTS.rf_lstm_path), key="cfg_rf_lstm_path")
        p2 = st.text_input("LSTM Models Path", value=cfg("lstm_models_path", DEFAULT_ARTIFACTS.lstm_models_path), key="cfg_lstm_models_path")
        p3 = st.text_input("LSTM+RF Features Path", value=cfg("rf_lstm_feats_path", DEFAULT_ARTIFACTS.rf_lstm_feats_path), key="cfg_rf_lstm_feats_path")
        p4 = st.text_input("LSTM+RF Core Scalers Path", value=cfg("rf_lstm_scalers_path", DEFAULT_ARTIFACTS.rf_lstm_scalers_path), key="cfg_rf_lstm_scalers_path")
        seq = st.number_input("LSTM Sequence Length", min_value=5, max_value=200, value=cfg("seq_len", DEFAULT_ARTIFACTS.seq_len), key="cfg_seq_len")
        if st.button("Save This Model's Paths", key="save_lstm", use_container_width=True):
            st.session_state["artifacts_config"]["rf_lstm_path"] = st.session_state.get("cfg_rf_lstm_path", p1)
            st.session_state["artifacts_config"]["lstm_models_path"] = st.session_state.get("cfg_lstm_models_path", p2)
            st.session_state["artifacts_config"]["rf_lstm_feats_path"] = st.session_state.get("cfg_rf_lstm_feats_path", p3)
            st.session_state["artifacts_config"]["rf_lstm_scalers_path"] = st.session_state.get("cfg_rf_lstm_scalers_path", p4)
            st.session_state["artifacts_config"]["seq_len"] = int(st.session_state.get("cfg_seq_len", seq))
            st.session_state["artifacts_dir"] = st.session_state.get("config_artifacts_dir", art_dir)
            st.session_state["config_last_saved_model"] = selected_model
            _art = (st.session_state.get("config_artifacts_dir") or art_dir or "").strip() or "artifacts"
            st.session_state["config_last_saved_ok"] = _model_paths_verified(
                _art, st.session_state["artifacts_config"],
                ["rf_lstm_path", "lstm_models_path", "rf_lstm_feats_path", "rf_lstm_scalers_path"],
            )
            st.rerun()
        if st.session_state.get("config_last_saved_model") == selected_model:
            if st.session_state.get("config_last_saved_ok", False):
                st.success(f"{selected_model} saved and verified (files found).")
            else:
                st.warning("Paths saved, but one or more files were not found. Check the artifacts folder and paths above.")

    else:  # Isolation Forest + Random Forest (3-Class)
        st.markdown("**Paths for Isolation Forest + Random Forest (3-Class)**")
        st.caption("Paths under the artifacts folder above.")
        p1 = st.text_input("3-Label Model Path", value=cfg("rf_3_path", DEFAULT_ARTIFACTS.rf_3_path), key="cfg_rf_3_path")
        p2 = st.text_input("3-Label IF Models Path", value=cfg("iforest_3_path", DEFAULT_ARTIFACTS.iforest_3_path), key="cfg_iforest_3_path")
        p3 = st.text_input("3-Label Features Path", value=cfg("feats_3_path", DEFAULT_ARTIFACTS.feats_3_path), key="cfg_feats_3_path")
        p4 = st.text_input("3-Label Core Scalers Path", value=cfg("scalers_3_path", DEFAULT_ARTIFACTS.scalers_3_path), key="cfg_scalers_3_path")
        if st.button("Save This Model's Paths", key="save_3", use_container_width=True):
            st.session_state["artifacts_config"]["rf_3_path"] = st.session_state.get("cfg_rf_3_path", p1)
            st.session_state["artifacts_config"]["iforest_3_path"] = st.session_state.get("cfg_iforest_3_path", p2)
            st.session_state["artifacts_config"]["feats_3_path"] = st.session_state.get("cfg_feats_3_path", p3)
            st.session_state["artifacts_config"]["scalers_3_path"] = st.session_state.get("cfg_scalers_3_path", p4)
            st.session_state["artifacts_dir"] = st.session_state.get("config_artifacts_dir", art_dir)
            st.session_state["config_last_saved_model"] = selected_model
            _art = (st.session_state.get("config_artifacts_dir") or art_dir or "").strip() or "artifacts"
            st.session_state["config_last_saved_ok"] = _model_paths_verified(
                _art, st.session_state["artifacts_config"],
                ["rf_3_path", "iforest_3_path", "feats_3_path", "scalers_3_path"],
            )
            st.rerun()
        if st.session_state.get("config_last_saved_model") == selected_model:
            if st.session_state.get("config_last_saved_ok", False):
                st.success(f"{selected_model} saved and verified (files found).")
            else:
                st.warning("Paths saved, but one or more files were not found. Check the artifacts folder and paths above.")

st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
if st.button("← Back to Home", key="config_go_home", use_container_width=True):
    st.switch_page("home.py")
