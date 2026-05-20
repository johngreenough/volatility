import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import streamlit as st

warnings.filterwarnings("ignore")

# Repository root (parent of `streamlit_app/`) for resolving relative data paths.
_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelArtifacts:
    rf_baseline_path: str
    rf_baseline_feats_path: str
    rf_baseline_scalers_path: str

    rf_if_path: str
    iforest_models_path: str
    rf_if_feats_path: str
    rf_if_scalers_path: str

    rf_lstm_path: str
    lstm_models_path: str
    rf_lstm_feats_path: str
    rf_lstm_scalers_path: str
    seq_len: int

    rf_3_path: str
    iforest_3_path: str
    feats_3_path: str
    scalers_3_path: str


DEFAULT_ARTIFACTS = ModelArtifacts(
    rf_baseline_path        = "baseline/rf_best_recall.joblib",
    rf_baseline_feats_path  = "baseline/rf_feature_columns.joblib",
    rf_baseline_scalers_path= "baseline/rf_core_scalers.joblib",
    rf_if_path              = "iso_hybrid/rf_hybrid_best_recall.joblib",
    iforest_models_path     = "iso_hybrid/iforest_models.joblib",
    rf_if_feats_path        = "iso_hybrid/rf_feature_columns.joblib",
    rf_if_scalers_path      = "iso_hybrid/rf_core_scalers.joblib",
    rf_lstm_path            = "rf_hybrid_best_recall_1.joblib",
    lstm_models_path        = "lstm_ae_models.joblib",
    rf_lstm_feats_path      = "rf_feature_columns_1.joblib",
    rf_lstm_scalers_path    = "rf_core_scalers_1.joblib",
    seq_len                 = 30,
    rf_3_path               = "ifrf_3label/rf_hybrid_3label_best_recall.joblib",
    iforest_3_path          = "ifrf_3label/iforest_models_3label.joblib",
    feats_3_path            = "ifrf_3label/rf_feature_columns_3label.joblib",
    scalers_3_path          = "ifrf_3label/rf_core_scalers_3label.joblib",
)

# Bump when shipped DEFAULT_ARTIFACTS paths change so stale browser session picks up repo layouts.
ARTIFACTS_CONFIG_VERSION = 3


def default_artifacts_config_dict() -> dict:
    """Flat dict for st.session_state['artifacts_config'] (includes seq_len)."""
    return asdict(DEFAULT_ARTIFACTS)


def ensure_artifacts_session_defaults() -> None:
    """Sync session with repo defaults so dashboards work without visiting Configuration."""
    d = default_artifacts_config_dict()
    ver_key = "artifacts_config_version"
    cfg_key = "artifacts_config"
    if st.session_state.get(ver_key) != ARTIFACTS_CONFIG_VERSION or cfg_key not in st.session_state:
        st.session_state[cfg_key] = d.copy()
        st.session_state[ver_key] = ARTIFACTS_CONFIG_VERSION
    else:
        for k, v in d.items():
            if k not in st.session_state[cfg_key]:
                st.session_state[cfg_key][k] = v
    st.session_state.setdefault("artifacts_dir", "artifacts")


# =========================================================
# Data utilities
# =========================================================
def ensure_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure timestamp column exists and is properly formatted."""
    df = df.copy()

    # If timestamp exists as BOTH index level and column, drop the column and rebuild cleanly
    if "timestamp" in df.columns and (
        (df.index.name == "timestamp") or
        ("timestamp" in getattr(df.index, "names", []))
    ):
        df = df.drop(columns=["timestamp"])

    # If timestamp is in the index (DatetimeIndex or named index), move it to a column
    if isinstance(df.index, pd.DatetimeIndex) or df.index.name == "timestamp":
        df = df.reset_index()
        if "timestamp" not in df.columns:
            if "index" in df.columns:
                df = df.rename(columns={"index": "timestamp"})

    # If timestamp column exists now, parse + sort
    if "timestamp" in df.columns:
        ts = df["timestamp"]
        if pd.api.types.is_numeric_dtype(ts):
            # Heuristic to infer epoch unit (s/ms/ns)
            max_val = ts.dropna().max()
            if max_val < 1e12:      # seconds
                df["timestamp"] = pd.to_datetime(ts, errors="coerce", unit="s")
            elif max_val < 1e15:    # milliseconds
                df["timestamp"] = pd.to_datetime(ts, errors="coerce", unit="ms")
            else:                   # nanoseconds (default)
                df["timestamp"] = pd.to_datetime(ts, errors="coerce")
        else:
            df["timestamp"] = pd.to_datetime(ts, errors="coerce")
        df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    else:
        # absolute fallback
        df["timestamp"] = pd.RangeIndex(len(df))

    return df


def preprocess_hvac_mode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "hvacMode" in df.columns:
        df["hvacMode"] = df["hvacMode"].astype(str)
        dummies = pd.get_dummies(df["hvacMode"], prefix="hvacMode")
        df = pd.concat([df.drop(columns=["hvacMode"]), dummies], axis=1)
    return df


def load_dataframe(uploaded_file, path_input: str | None) -> pd.DataFrame | None:
    if uploaded_file is not None:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file)
        if name.endswith(".parquet"):
            return pd.read_parquet(uploaded_file)

    if path_input:
        candidates = [path_input]
        p = Path(path_input)
        if not p.is_absolute():
            candidates.append(str(_REPO_ROOT / path_input))
        for pth in candidates:
            if os.path.exists(pth):
                if pth.lower().endswith(".csv"):
                    return pd.read_csv(pth)
                if pth.lower().endswith(".parquet"):
                    return pd.read_parquet(pth)

    return None


# =========================================================
# Scaling and feature alignment
# =========================================================

def apply_per_core_scaling(sub_df: pd.DataFrame, feature_cols: list, core_id: str, core_scalers: dict | object | None) -> pd.DataFrame:
    """Apply per-core scaling or a single global scaler. core_scalers can be a dict {core_id: (cols, scaler)} or a StandardScaler for global scaling."""
    sub = sub_df.copy()
    keep_cols = [c for c in ["label", "core_id", "timestamp"] if c in sub.columns]

    X = sub[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if core_scalers is None:
        return pd.concat([sub[keep_cols], X], axis=1)

    # Single global scaler (e.g. IF+RF global-only model)
    if hasattr(core_scalers, "transform") and not isinstance(core_scalers, dict):
        cols = list(getattr(core_scalers, "feature_names_in_", feature_cols))
        X_aligned = X.reindex(columns=cols, fill_value=0.0)
        X_aligned = X_aligned.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_scaled = core_scalers.transform(X_aligned)
        out = pd.DataFrame(X_scaled, columns=cols, index=sub.index)
        return pd.concat([sub[keep_cols], out], axis=1)

    # Per-core dict: core_id -> (cols, scaler)
    if isinstance(core_scalers, dict) and core_id in core_scalers:
        cols, scaler = core_scalers[core_id]
        X_scaled = X.reindex(columns=cols, fill_value=0.0)
        X_scaled = X_scaled.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if len(cols) > 0:
            X_scaled[cols] = scaler.transform(X_scaled[cols])
        extra_cols = [c for c in X.columns if c not in cols]
        if extra_cols:
            X_scaled = pd.concat([X_scaled, X[extra_cols]], axis=1)
        return pd.concat([sub[keep_cols], X_scaled], axis=1)

    return pd.concat([sub[keep_cols], X], axis=1)


def align_to_model_features(model, df: pd.DataFrame, fallback_cols=None) -> pd.DataFrame:
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
    elif fallback_cols is not None:
        cols = list(fallback_cols)
    else:
        raise ValueError("No feature list available to align input.")

    X = df.reindex(columns=cols, fill_value=0.0)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X


# =========================================================
# Anomaly scores
# =========================================================

def add_iforest_score(df_scaled: pd.DataFrame, base_features: list, iforest_models: dict) -> pd.DataFrame:
    df = df_scaled.copy()
    if iforest_models is None or len(df) == 0:
        df["iforest_score"] = 0.0
        return df

    cid = str(df["core_id"].iloc[0]) if "core_id" in df.columns else None
    if cid not in iforest_models:
        df["iforest_score"] = 0.0
        return df

    m = iforest_models[cid]
    if hasattr(m, "feature_names_in_"):
        cols = list(m.feature_names_in_)
    else:
        cols = list(base_features)

    X = df.reindex(columns=cols, fill_value=0.0)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    score = -m.decision_function(X)
    score = np.asarray(score, dtype=float)
    if score.std() > 1e-6:
        score = (score - score.mean()) / score.std()

    df["iforest_score"] = score
    return df


def make_sequences(X: np.ndarray, seq_len: int) -> np.ndarray:
    if len(X) < seq_len:
        return np.empty((0, seq_len, X.shape[1]), dtype=float)
    return np.array([X[i:i + seq_len] for i in range(len(X) - seq_len + 1)], dtype=float)


def add_lstm_ae_score(df_scaled: pd.DataFrame, base_features: list, ae_models: dict, seq_len: int) -> pd.DataFrame:
    df = df_scaled.copy()
    cid = str(df["core_id"].iloc[0]) if "core_id" in df.columns and len(df) else None

    if ae_models is None or cid not in ae_models:
        df["lstm_ae_score"] = 0.0
        return df

    model = ae_models[cid]

    X = df[base_features].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    X_seq = make_sequences(X, seq_len)
    if len(X_seq) == 0:
        df["lstm_ae_score"] = 0.0
        return df

    recon = model.predict(X_seq, verbose=0)
    mse = np.mean((X_seq - recon) ** 2, axis=(1, 2))

    padded = np.concatenate([np.repeat(mse[0], seq_len - 1), mse])

    if padded.std() > 1e-6:
        padded = (padded - padded.mean()) / padded.std()

    df["lstm_ae_score"] = padded
    df["lstm_ae_score"] = df["lstm_ae_score"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


# =========================================================
# Model loading
# =========================================================

# Project root (parent of streamlit_app) so artifacts resolve when cwd differs (e.g. streamlit run from app dir)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource(show_spinner=False)
def load_joblib(path: str):
    if not path or not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def _artifact_path(base_dir: str, fname: str) -> str:
    """Resolve path: try base_dir (cwd then project root), then project root, then lstm_hybrid/ for LSTM files."""
    p = os.path.join(base_dir, fname)
    if os.path.exists(p):
        return p
    parts = fname.replace("\\", "/").split("/")
    p_from_root = (_PROJECT_ROOT / base_dir).joinpath(*parts)
    if p_from_root.exists():
        return str(p_from_root)
    # Notebook (e.g. Hybrid_lstm_RF.ipynb) often dumps to project root
    p_direct = _PROJECT_ROOT.joinpath(*parts)
    if p_direct.exists():
        return str(p_direct)
    # Optional: LSTM artifacts in lstm_hybrid/ subfolder
    lstm_names = ("lstm_ae_models.joblib", "rf_hybrid_best_recall_1.joblib", "rf_feature_columns_1.joblib", "rf_core_scalers_1.joblib")
    if parts[-1] in lstm_names:
        p_hybrid = (_PROJECT_ROOT / "lstm_hybrid").joinpath(*parts)
        if p_hybrid.exists():
            return str(p_hybrid)
    return p


def load_all_artifacts(artifacts: ModelArtifacts, base_dir: str) -> dict:
    from modules.inference import load_lstm_ae_cached, load_lstm_artifact_cached

    def p(fname: str) -> str:
        return _artifact_path(base_dir, fname)

    return {
        "rf_baseline": load_joblib(p(artifacts.rf_baseline_path)),
        "baseline_feats": load_joblib(p(artifacts.rf_baseline_feats_path)),
        "baseline_scalers": load_joblib(p(artifacts.rf_baseline_scalers_path)),
        "rf_if": load_joblib(p(artifacts.rf_if_path)),
        "iforest_models": load_joblib(p(artifacts.iforest_models_path)),
        "if_feats": load_joblib(p(artifacts.rf_if_feats_path)),
        "if_scalers": load_joblib(p(artifacts.rf_if_scalers_path)),
        "rf_lstm": load_lstm_artifact_cached(p(artifacts.rf_lstm_path)),
        "ae_models": load_lstm_ae_cached(p(artifacts.lstm_models_path)),
        "lstm_feats": load_lstm_artifact_cached(p(artifacts.rf_lstm_feats_path)),
        "lstm_scalers": load_lstm_artifact_cached(p(artifacts.rf_lstm_scalers_path)),
        "rf_3": load_joblib(p(artifacts.rf_3_path)),
        "iforest_3": load_joblib(p(artifacts.iforest_3_path)),
        "feats_3": load_joblib(p(artifacts.feats_3_path)),
        "scalers_3": load_joblib(p(artifacts.scalers_3_path)),
    }
