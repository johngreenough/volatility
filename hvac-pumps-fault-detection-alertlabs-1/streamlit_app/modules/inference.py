"""Model loading and inference orchestration."""

from __future__ import annotations

import os
import queue
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from multiprocessing import Process, Queue
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from lib import DEFAULT_ARTIFACTS
from modules.model_utils import (
    apply_per_core_scaling,
    add_iforest_score,
    add_lstm_ae_score,
    align_to_model_features,
    rf_binary_predict_proba,
    load_joblib,
)


# Project root so artifact paths work when Streamlit cwd is not the repo root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Manual cache for LSTM AE (Keras) joblib so we never re-run the fragile load after success
_LSTM_AE_CACHE: dict[str, object] = {}

# Session key for surfacing LSTM load errors (TF/Keras mismatch, timeout, etc.)
LSTM_LOAD_ERROR_KEY = "lstm_load_error"

LSTM_AE_LOAD_TIMEOUT_SECONDS = 90
# Total time allowed for loading all LSTM artifacts (RF + AE + feats + scalers); any hang bails out
LSTM_FULL_LOAD_TIMEOUT_SECONDS = 60
# Time allowed for LSTM inference (add_lstm_ae_score + RF predict); first run can be slow (TF init)
LSTM_INFERENCE_TIMEOUT_SECONDS = 180


def _path_in_dir(folder: str, fname: str) -> str:
    """Resolve path: try folder (cwd then project root), then project root, then lstm_hybrid/ for LSTM files."""
    p = os.path.join(folder, fname)
    if os.path.exists(p):
        return os.path.abspath(p)
    parts = fname.replace("\\", "/").split("/")
    p_from_root = (_PROJECT_ROOT / folder).joinpath(*parts)
    if p_from_root.exists():
        return str(p_from_root.resolve())
    # Notebook (e.g. Hybrid_lstm_RF.ipynb) often dumps to project root
    p_direct = _PROJECT_ROOT.joinpath(*parts)
    if p_direct.exists():
        return str(p_direct.resolve())
    # Optional: LSTM artifacts in lstm_hybrid/ subfolder (under folder or at project root)
    lstm_names = ("lstm_ae_models.joblib", "rf_hybrid_best_recall_1.joblib", "rf_feature_columns_1.joblib", "rf_core_scalers_1.joblib")
    if parts[-1] in lstm_names:
        p_hybrid_under_folder = (Path(folder) if os.path.isabs(folder) else _PROJECT_ROOT / folder) / "lstm_hybrid" / parts[-1]
        if p_hybrid_under_folder.exists():
            return str(Path(p_hybrid_under_folder).resolve())
        p_hybrid = (_PROJECT_ROOT / "lstm_hybrid").joinpath(*parts)
        if p_hybrid.exists():
            return str(p_hybrid.resolve())
    return os.path.abspath(p) if os.path.isabs(p) else p


@st.cache_resource(show_spinner=False)
def _load_lstm_joblib_cached(path: str):
    """Load one joblib from path (non-Keras). Only call with an existing path so we never cache None."""
    try:
        return joblib.load(path)
    except Exception:
        return None


def load_lstm_artifact_cached(path: str):
    """Load LSTM-related joblib (RF, feats, scalers); use global cache when path exists. Never caches None."""
    if path and os.path.exists(path):
        return _load_lstm_joblib_cached(path)
    return load_joblib(path) if path else None


def _load_ae_models_with_timeout(path: str, timeout_seconds: int = LSTM_AE_LOAD_TIMEOUT_SECONDS) -> tuple[object | None, str | None]:
    """
    Load LSTM AE (Keras) joblib in a thread with timeout. Joblib-unpickling Keras can hang or crash
    on TF/Keras version mismatch, different OS/Python, or missing custom objects.
    Returns (ae_models, None) on success, (None, error_message) on timeout or exception.
    """
    if not path or not os.path.exists(path):
        resolved = os.path.abspath(path) if path else "(none)"
        return None, f"LSTM AE path does not exist. Tried: {resolved}. Train and save from Hybrid_lstm_RF.ipynb, then put lstm_ae_models.joblib in the artifacts folder (or project root, or lstm_hybrid/)."
    if path in _LSTM_AE_CACHE:
        return _LSTM_AE_CACHE[path], None

    def _do_load() -> tuple[object | None, str | None]:
        try:
            obj = joblib.load(path)
            return obj, None
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"

    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(_do_load)
            try:
                result, load_err = future.result(timeout=timeout_seconds)
            except FuturesTimeoutError:
                return (
                    None,
                    f"LSTM autoencoder load timed out after {timeout_seconds}s. "
                    "Usually caused by TensorFlow/Keras version mismatch or different Python/OS. "
                    "Save the model with the same environment as this app.",
                )
        if load_err:
            return None, f"LSTM autoencoder failed to load: {load_err} Common cause: TensorFlow/Keras version mismatch—train and save with the same Python/TF/Keras as this app."
        if result is not None:
            _LSTM_AE_CACHE[path] = result
        return result, None
    except Exception as e:
        return (
            None,
            f"LSTM autoencoder failed to load: {type(e).__name__}: {e}. "
            "Common cause: TensorFlow/Keras version mismatch—train and save with the same Python/TF/Keras as this app.",
        )


def load_lstm_ae_cached(path: str) -> object | None:
    """Load LSTM AE joblib with timeout. Sets st.session_state[LSTM_LOAD_ERROR_KEY] on failure. Used by Dashboard and Fleet."""
    if LSTM_LOAD_ERROR_KEY in st.session_state:
        del st.session_state[LSTM_LOAD_ERROR_KEY]
    ae_models, err = _load_ae_models_with_timeout(path)
    if err:
        st.session_state[LSTM_LOAD_ERROR_KEY] = err
    return ae_models


def load_artifacts(art_dir: str, config: dict) -> dict:
    """Load all model artifacts from the configured paths."""
    da = DEFAULT_ARTIFACTS
    return {
        "rf_baseline": load_joblib(_path_in_dir(art_dir, config.get("rf_baseline_path", da.rf_baseline_path))),
        "baseline_feats": load_joblib(_path_in_dir(art_dir, config.get("rf_baseline_feats_path", da.rf_baseline_feats_path))),
        "baseline_scalers": load_joblib(_path_in_dir(art_dir, config.get("rf_baseline_scalers_path", da.rf_baseline_scalers_path))),
        "rf_if": load_joblib(_path_in_dir(art_dir, config.get("rf_if_path", da.rf_if_path))),
        "iforest_models": load_joblib(_path_in_dir(art_dir, config.get("iforest_models_path", da.iforest_models_path))),
        "if_feats": load_joblib(_path_in_dir(art_dir, config.get("rf_if_feats_path", da.rf_if_feats_path))),
        "if_scalers": load_joblib(_path_in_dir(art_dir, config.get("rf_if_scalers_path", da.rf_if_scalers_path))),
        "rf_lstm": load_joblib(_path_in_dir(art_dir, config.get("rf_lstm_path", da.rf_lstm_path))),
        "ae_models": load_joblib(_path_in_dir(art_dir, config.get("lstm_models_path", da.lstm_models_path))),
        "lstm_feats": load_joblib(_path_in_dir(art_dir, config.get("rf_lstm_feats_path", da.rf_lstm_feats_path))),
        "lstm_scalers": load_joblib(_path_in_dir(art_dir, config.get("rf_lstm_scalers_path", da.rf_lstm_scalers_path))),
        "rf_3": load_joblib(_path_in_dir(art_dir, config.get("rf_3_path", da.rf_3_path))),
        "iforest_3": load_joblib(_path_in_dir(art_dir, config.get("iforest_3_path", da.iforest_3_path))),
        "feats_3": load_joblib(_path_in_dir(art_dir, config.get("feats_3_path", da.feats_3_path))),
        "scalers_3": load_joblib(_path_in_dir(art_dir, config.get("scalers_3_path", da.scalers_3_path))),
    }


def _resolve_lstm_paths(art_dir: str, config: dict) -> tuple[str, str, str, str]:
    """Resolve the four LSTM artifact paths (for cache keying and loading)."""
    da = DEFAULT_ARTIFACTS
    return (
        _path_in_dir(art_dir, config.get("rf_lstm_path", da.rf_lstm_path)),
        _path_in_dir(art_dir, config.get("lstm_models_path", da.lstm_models_path)),
        _path_in_dir(art_dir, config.get("rf_lstm_feats_path", da.rf_lstm_feats_path)),
        _path_in_dir(art_dir, config.get("rf_lstm_scalers_path", da.rf_lstm_scalers_path)),
    )


def _load_lstm_artifacts_impl(art_dir: str, config: dict) -> dict:
    """Do the actual LSTM loads (no timeout). Used inside a thread with an outer timeout."""
    p_rf, p_ae, p_feats, p_scalers = _resolve_lstm_paths(art_dir, config)
    rf_lstm = load_lstm_artifact_cached(p_rf)
    ae_models, ae_error = _load_ae_models_with_timeout(p_ae, timeout_seconds=LSTM_AE_LOAD_TIMEOUT_SECONDS)
    lstm_feats = load_lstm_artifact_cached(p_feats)
    lstm_scalers = load_lstm_artifact_cached(p_scalers)
    return {
        "rf_lstm": rf_lstm,
        "ae_models": ae_models,
        "lstm_feats": lstm_feats,
        "lstm_scalers": lstm_scalers,
        "_ae_error": ae_error,
    }


def _load_lstm_artifacts(
    art_dir: str, config: dict, progress_callback=None
) -> dict:
    """Load LSTM artifacts inside a single thread with a hard timeout so any hang (RF, AE, etc.) bails out."""
    if LSTM_LOAD_ERROR_KEY in st.session_state:
        del st.session_state[LSTM_LOAD_ERROR_KEY]

    def _p(pct: float, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    _p(0.70, f"Loading LSTM models (max {LSTM_FULL_LOAD_TIMEOUT_SECONDS}s)…")

    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(_load_lstm_artifacts_impl, art_dir, config)
            try:
                out = future.result(timeout=LSTM_FULL_LOAD_TIMEOUT_SECONDS)
            except FuturesTimeoutError:
                err = (
                    f"LSTM load timed out after {LSTM_FULL_LOAD_TIMEOUT_SECONDS}s. "
                    "TensorFlow/Keras version mismatch or incompatible artifact—use the same Python/TF/Keras when saving."
                )
                st.session_state[LSTM_LOAD_ERROR_KEY] = err
                _p(0.85, "Timed out.")
                return {
                    "rf_lstm": None,
                    "ae_models": None,
                    "lstm_feats": None,
                    "lstm_scalers": None,
                }
        ae_error = out.pop("_ae_error", None)
        if ae_error:
            st.session_state[LSTM_LOAD_ERROR_KEY] = ae_error
        _p(0.85, "LSTM artifacts ready.")
        return out
    except Exception as e:
        err = f"LSTM load failed: {type(e).__name__}: {e}"
        st.session_state[LSTM_LOAD_ERROR_KEY] = err
        _p(0.85, "Error.")
        return {
            "rf_lstm": None,
            "ae_models": None,
            "lstm_feats": None,
            "lstm_scalers": None,
        }


def load_lstm_artifacts_with_progress(art_dir: str, config: dict, set_progress=None) -> dict:
    """Load LSTM artifacts with progress updates. Uses global cache so subsequent loads are instant."""
    return _load_lstm_artifacts(art_dir, config, progress_callback=set_progress)


def load_lstm_predictor_artifacts_only(art_dir: str, config: dict) -> dict:
    """Load only RF + feature list for LSTM (no autoencoder). Used after a run when full artifacts are not kept in session."""
    da = DEFAULT_ARTIFACTS
    p_rf = _path_in_dir(art_dir, config.get("rf_lstm_path", da.rf_lstm_path))
    p_feats = _path_in_dir(art_dir, config.get("rf_lstm_feats_path", da.rf_lstm_feats_path))
    return {
        "rf_lstm": load_lstm_artifact_cached(p_rf),
        "lstm_feats": load_lstm_artifact_cached(p_feats),
    }


def _load_artifacts_for_model_impl(art_dir: str, config: dict, model_choice: str) -> dict:
    """Load only the artifacts needed for the selected model (implementation)."""
    da = DEFAULT_ARTIFACTS
    if model_choice == "Baseline RF (binary)":
        return {
            "rf_baseline": load_joblib(_path_in_dir(art_dir, config.get("rf_baseline_path", da.rf_baseline_path))),
            "baseline_feats": load_joblib(_path_in_dir(art_dir, config.get("rf_baseline_feats_path", da.rf_baseline_feats_path))),
            "baseline_scalers": load_joblib(_path_in_dir(art_dir, config.get("rf_baseline_scalers_path", da.rf_baseline_scalers_path))),
        }

    if model_choice == "IF + RF Hybrid (binary)":
        return {
            "rf_if": load_joblib(_path_in_dir(art_dir, config.get("rf_if_path", da.rf_if_path))),
            "iforest_models": load_joblib(_path_in_dir(art_dir, config.get("iforest_models_path", da.iforest_models_path))),
            "if_feats": load_joblib(_path_in_dir(art_dir, config.get("rf_if_feats_path", da.rf_if_feats_path))),
            "if_scalers": load_joblib(_path_in_dir(art_dir, config.get("rf_if_scalers_path", da.rf_if_scalers_path))),
        }

    # 3-label model
    if model_choice == "IF + RF Hybrid (3-label: 0/2/1)":
        return {
            "rf_3": load_joblib(_path_in_dir(art_dir, config.get("rf_3_path", da.rf_3_path))),
            "iforest_3": load_joblib(_path_in_dir(art_dir, config.get("iforest_3_path", da.iforest_3_path))),
            "feats_3": load_joblib(_path_in_dir(art_dir, config.get("feats_3_path", da.feats_3_path))),
            "scalers_3": load_joblib(_path_in_dir(art_dir, config.get("scalers_3_path", da.scalers_3_path))),
        }

    return {}


@st.cache_resource(show_spinner=False)
def _load_artifacts_for_model_cached(art_dir: str, model_choice: str, _config_tuple: tuple) -> dict:
    """Cached artifact loader; config as hashable tuple."""
    config = dict(_config_tuple)
    return _load_artifacts_for_model_impl(art_dir, config, model_choice)


def load_artifacts_for_model(art_dir: str, config: dict, model_choice: str) -> dict:
    """Load only the artifacts needed for the selected model. Cached for non-LSTM models."""
    if model_choice == "LSTM-AE + RF Hybrid (binary)":
        return _load_lstm_artifacts(art_dir, config, progress_callback=None)
    return _load_artifacts_for_model_cached(art_dir, model_choice, tuple(sorted(config.items())))


def run_model(
    model_choice: str,
    core_id: str,
    core_df_model: pd.DataFrame,
    core_df_model_3label: pd.DataFrame,
    artifacts: dict,
    thresholds: dict,
    rolling: int,
    seq_len: int,
):
    """Run a selected model and return outputs plus display metadata."""
    if model_choice == "Baseline RF (binary)":
        rf = artifacts["rf_baseline"]
        feats = artifacts["baseline_feats"]
        scalers = artifacts["baseline_scalers"]
        if rf is None or feats is None:
            return None, None, None, "Baseline artifacts missing.", None

        feature_cols = [c for c in feats if c in core_df_model.columns]
        df_scaled = apply_per_core_scaling(core_df_model, feature_cols, core_id, scalers)
        X = align_to_model_features(rf, df_scaled, fallback_cols=feats)
        prob = rf_binary_predict_proba(rf, X)
        if rolling > 1:
            prob = pd.Series(prob).rolling(rolling, min_periods=1).mean().values
        pred = (prob > thresholds["baseline"]).astype(int)

        return df_scaled, pred, prob, None, {
            "report_labels": [0, 1],
            "report_names": ["Normal (0)", "Failure (1)"],
            "title": "Baseline RF — timeline (true vs pred) + probability",
            "is_3label": False,
        }

    if model_choice == "IF + RF Hybrid (binary)":
        rf = artifacts["rf_if"]
        feats = artifacts["if_feats"]
        scalers = artifacts["if_scalers"]
        iforest_models = artifacts["iforest_models"]
        if rf is None or feats is None:
            return None, None, None, "IF hybrid artifacts missing.", None

        base_features = [c for c in feats if c != "iforest_score" and c in core_df_model.columns]
        df_scaled = apply_per_core_scaling(core_df_model, base_features, core_id, scalers)
        df_h = add_iforest_score(df_scaled, base_features, iforest_models)
        X = align_to_model_features(rf, df_h, fallback_cols=feats)
        prob = rf_binary_predict_proba(rf, X)
        if rolling > 1:
            prob = pd.Series(prob).rolling(rolling, min_periods=1).mean().values
        pred = (prob > thresholds["if"]).astype(int)

        return df_h, pred, prob, None, {
            "report_labels": [0, 1],
            "report_names": ["Normal (0)", "Failure (1)"],
            "title": "IF + RF Hybrid — timeline (true vs pred) + probability",
            "is_3label": False,
        }

    if model_choice == "LSTM-AE + RF Hybrid (binary)":
        rf = artifacts["rf_lstm"]
        feats = artifacts["lstm_feats"]
        scalers = artifacts["lstm_scalers"]
        ae_models = artifacts["ae_models"]
        if rf is None or feats is None:
            return None, None, None, "LSTM hybrid artifacts missing. Add rf_hybrid_best_recall_1.joblib, lstm_ae_models.joblib, rf_feature_columns_1.joblib, rf_core_scalers_1.joblib to the artifacts folder (or project root, or lstm_hybrid/). Train from Hybrid_lstm_RF.ipynb if needed. Check Configuration page for paths.", None

        base_features = [c for c in feats if c != "lstm_ae_score" and c in core_df_model.columns]
        df_scaled = apply_per_core_scaling(core_df_model, base_features, core_id, scalers)
        df_h = add_lstm_ae_score(df_scaled, base_features, ae_models, int(seq_len))
        X = align_to_model_features(rf, df_h, fallback_cols=feats)
        prob = rf_binary_predict_proba(rf, X)
        if rolling > 1:
            prob = pd.Series(prob).rolling(rolling, min_periods=1).mean().values
        pred = (prob > thresholds["lstm"]).astype(int)

        return df_h, pred, prob, None, {
            "report_labels": [0, 1],
            "report_names": ["Normal (0)", "Failure (1)"],
            "title": "LSTM-AE + RF Hybrid — timeline (true vs pred) + probability",
            "is_3label": False,
        }

    # 3-label model
    rf = artifacts["rf_3"]
    feats = artifacts["feats_3"]
    scalers = artifacts["scalers_3"]
    iforest_models = artifacts["iforest_3"]
    if rf is None or feats is None:
        return None, None, None, "3-label artifacts missing.", None

    base_features = [c for c in feats if c != "iforest_score" and c in core_df_model_3label.columns]
    df_scaled = apply_per_core_scaling(core_df_model_3label, base_features, core_id, scalers)
    df_h = add_iforest_score(df_scaled, base_features, iforest_models)
    X = align_to_model_features(rf, df_h, fallback_cols=feats)

    pred = rf.predict(X)
    prob = None
    if hasattr(rf, "predict_proba"):
        proba = rf.predict_proba(X)
        prob = proba.max(axis=1)
        if rolling > 1:
            prob = pd.Series(prob).rolling(rolling, min_periods=1).mean().values

    return df_h, pred, prob, None, {
        "report_labels": [0, 2, 1],
        "report_names": ["Normal (0)", "Pre-Failure (2)", "Failure (1)"],
        "title": "3-label IF + RF Hybrid — timeline (true vs pred) + confidence",
        "is_3label": True,
    }


def _lstm_inference_worker(
    out_queue: Queue,
    art_dir: str,
    config: dict,
    core_df_model: pd.DataFrame,
    core_df_model_3label: pd.DataFrame,
    core_id: str,
    thresholds: dict,
    rolling: int,
    seq_len: int,
) -> None:
    """Runs in a subprocess. Loads LSTM artifacts from disk, runs run_model, puts (flag, result) in queue.
    Note: The subprocess imports this module (and thus Streamlit), which can log 'missing ScriptRunContext'
    warnings in the terminal—those are expected and can be ignored."""
    try:
        artifacts = _load_lstm_artifacts_impl(art_dir, config)
        result = run_model(
            "LSTM-AE + RF Hybrid (binary)",
            core_id=core_id,
            core_df_model=core_df_model,
            core_df_model_3label=core_df_model_3label,
            artifacts=artifacts,
            thresholds=thresholds,
            rolling=rolling,
            seq_len=seq_len,
        )
        out_queue.put(("ok", result))
    except Exception as e:
        out_queue.put(("error", (None, None, None, str(e), None)))


def run_model_with_timeout(
    model_choice: str,
    core_id: str,
    core_df_model: pd.DataFrame,
    core_df_model_3label: pd.DataFrame,
    artifacts: dict,
    thresholds: dict,
    rolling: int,
    seq_len: int,
    timeout_seconds: int = LSTM_INFERENCE_TIMEOUT_SECONDS,
    art_dir: str | None = None,
    config: dict | None = None,
):
    """
    Run model; for LSTM, run inference in a subprocess with timeout so Keras predict() cannot hang
    (thread timeout is unreliable when the worker holds the GIL).
    art_dir and config are required when model_choice is LSTM (so the subprocess can load artifacts).
    Returns same (df_used, y_pred, prob, err, meta) as run_model.
    """
    if model_choice != "LSTM-AE + RF Hybrid (binary)":
        return run_model(
            model_choice=model_choice,
            core_id=core_id,
            core_df_model=core_df_model,
            core_df_model_3label=core_df_model_3label,
            artifacts=artifacts,
            thresholds=thresholds,
            rolling=rolling,
            seq_len=seq_len,
        )

    if not art_dir or config is None:
        return None, None, None, "LSTM requires art_dir and config for subprocess.", None

    out_queue: Queue = Queue()
    p = Process(
        target=_lstm_inference_worker,
        args=(
            out_queue,
            art_dir,
            config,
            core_df_model,
            core_df_model_3label,
            core_id,
            thresholds,
            rolling,
            seq_len,
        ),
    )
    p.start()
    try:
        flag, result = out_queue.get(timeout=timeout_seconds)
        p.join(timeout=2)
        if flag == "ok":
            return result
        return result  # error tuple
    except queue.Empty:
        p.terminate()
        p.join(timeout=5)
        err_msg = (
            f"LSTM inference timed out after {timeout_seconds}s. "
            "Use the same TensorFlow/Keras and Python as when you trained (see requirements.txt: tensorflow>=2.14, keras>=3). "
            "If you trained in Hybrid_lstm_RF.ipynb, run the app from the same environment (e.g. the same venv and Python version)."
        )
        if LSTM_LOAD_ERROR_KEY in st.session_state:
            del st.session_state[LSTM_LOAD_ERROR_KEY]
        st.session_state[LSTM_LOAD_ERROR_KEY] = err_msg
        return None, None, None, "LSTM inference timed out.", None
