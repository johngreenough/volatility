"""Model preprocessing, scoring, and inference utilities."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import streamlit as st


def apply_per_core_scaling(
    sub_df: pd.DataFrame,
    feature_cols: list,
    core_id: str,
    core_scalers: dict | object | None,
) -> pd.DataFrame:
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


def add_iforest_score(df_scaled: pd.DataFrame, base_features: list, iforest_models: dict) -> pd.DataFrame:
    """Add Isolation Forest anomaly score (higher = more anomalous)."""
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
    """Create overlapping sequences for LSTM input."""
    if len(X) < seq_len:
        return np.empty((0, seq_len, X.shape[1]), dtype=float)
    return np.array([X[i:i + seq_len] for i in range(len(X) - seq_len + 1)], dtype=float)


def add_lstm_ae_score(df_scaled: pd.DataFrame, base_features: list, ae_models: dict, seq_len: int) -> pd.DataFrame:
    """Add LSTM autoencoder reconstruction error score."""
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


def align_to_model_features(model, df: pd.DataFrame, fallback_cols=None) -> pd.DataFrame:
    """Align columns to match the model's expected feature list."""
    if hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
    elif fallback_cols is not None:
        cols = list(fallback_cols)
    else:
        raise ValueError("No feature list available to align input.")

    X = df.reindex(columns=cols, fill_value=0.0)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X


def rf_binary_predict_proba(rf, X: pd.DataFrame) -> np.ndarray:
    """Return probability of the positive class for binary RF."""
    proba = rf.predict_proba(X)
    if proba.shape[1] == 2:
        return proba[:, 1]
    return np.max(proba, axis=1)


@st.cache_resource(show_spinner=False)
def load_joblib(path: str):
    """Cached joblib loader. Returns None if path missing or load fails (e.g. sklearn/Keras version mismatch)."""
    if not path or not os.path.exists(path):
        return None
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        return None
