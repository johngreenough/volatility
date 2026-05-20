import os
from pathlib import Path

import numpy as np
import pandas as pd

from lib import (
    DEFAULT_ARTIFACTS,
    ModelArtifacts,
    load_all_artifacts,
    ensure_timestamp,
    preprocess_hvac_mode,
    apply_per_core_scaling,
    align_to_model_features,
    add_iforest_score,
    load_dataframe,
)
from defaults import DEFAULT_MODEL_NAME, DEFAULT_THRESHOLDS, DEFAULT_ROLLING


def rf_binary_predict_proba(rf, X: pd.DataFrame) -> np.ndarray:
    proba = rf.predict_proba(X)
    if proba.shape[1] == 2:
        return proba[:, 1]
    return np.max(proba, axis=1)


def run_default_model(core_id: str, df_core: pd.DataFrame, artifacts_loaded: dict):
    rf = artifacts_loaded["rf_if"]
    feats = artifacts_loaded["if_feats"]
    scalers = artifacts_loaded["if_scalers"]
    iforest_models = artifacts_loaded["iforest_models"]
    if rf is None or feats is None:
        return None, "IF hybrid artifacts missing."

    base_features = [c for c in feats if c != "iforest_score" and c in df_core.columns]
    df_scaled = apply_per_core_scaling(df_core, base_features, core_id, scalers)
    df_h = add_iforest_score(df_scaled, base_features, iforest_models)
    X = align_to_model_features(rf, df_h, fallback_cols=feats)
    prob = rf_binary_predict_proba(rf, X)
    pred = (prob > DEFAULT_THRESHOLDS[DEFAULT_MODEL_NAME]).astype(int)
    return (df_h, pred, prob), None


def main():
    data_path = os.environ.get("DATA_PATH", "data/final_df_2.parquet")
    artifacts_dir = os.environ.get("ARTIFACTS_DIR", ".")
    out_path = os.environ.get("OUT_PATH", "streamlit_app/cache/default_predictions.parquet")

    Path("streamlit_app/cache").mkdir(parents=True, exist_ok=True)

    df_raw = load_dataframe(None, data_path)
    if df_raw is None:
        raise RuntimeError(f"Could not load data from {data_path}")

    artifacts = ModelArtifacts(**DEFAULT_ARTIFACTS.__dict__)
    artifacts_loaded = load_all_artifacts(artifacts, artifacts_dir)

    records = []
    core_ids = sorted(df_raw["core_id"].astype(str).unique().tolist())
    for cid in core_ids:
        sub_raw = ensure_timestamp(df_raw[df_raw["core_id"].astype(str) == str(cid)].copy())
        sub_model = preprocess_hvac_mode(sub_raw.copy())

        result, err = run_default_model(str(cid), sub_model, artifacts_loaded)
        if err:
            print(f"Skipping core {cid}: {err}")
            continue

        df_used, pred, prob = result
        if DEFAULT_ROLLING > 1:
            prob = pd.Series(prob).rolling(DEFAULT_ROLLING, min_periods=1).mean().values
            pred = (prob > DEFAULT_THRESHOLDS[DEFAULT_MODEL_NAME]).astype(int)

        out = pd.DataFrame(
            {
                "timestamp": sub_raw["timestamp"].values,
                "core_id": str(cid),
                "y_true": sub_raw["label"].values,
                "y_pred": pred,
                "prob_or_conf": prob,
                "model_name": DEFAULT_MODEL_NAME,
                "threshold": DEFAULT_THRESHOLDS[DEFAULT_MODEL_NAME],
                "rolling": DEFAULT_ROLLING,
            }
        )
        records.append(out)

    if not records:
        raise RuntimeError("No cores processed. Check artifacts or data.")

    cache_df = pd.concat(records, ignore_index=True)
    cache_df.to_parquet(out_path, index=False)
    print(f"Saved default cache to {out_path} with {len(cache_df):,} rows.")


if __name__ == "__main__":
    main()
