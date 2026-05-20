"""Data loading and preparation helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from lib import load_dataframe, ensure_timestamp

# Project root (parent of `streamlit_app/`)
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_repo_data_path(path: str | None) -> str | None:
    """If path is relative, resolve against cwd first, then repo root."""
    if not path:
        return None
    if os.path.isfile(path):
        return path
    alt = _REPO_ROOT / path
    if alt.is_file():
        return str(alt)
    return None


def create_3label_dataset(df: pd.DataFrame, early_warning_days: int = 15) -> pd.DataFrame:
    """
    Convert binary labels (0/1) into a 3-label scheme:
    - 0 = Normal
    - 2 = Pre-failure (within early_warning_days before a failure)
    - 1 = Failure
    """
    df = df.copy()
    df = ensure_timestamp(df)

    df["label_3class"] = df["label"].copy()

    for core_id in df["core_id"].unique():
        core_mask = df["core_id"] == core_id
        core_df = df[core_mask].copy()

        failure_indices = core_df[core_df["label"] == 1].index
        if len(failure_indices) == 0:
            continue

        for fail_idx in failure_indices:
            fail_time = core_df.loc[fail_idx, "timestamp"]
            early_warning_start = fail_time - pd.Timedelta(days=early_warning_days)

            warning_mask = (
                (core_df["timestamp"] >= early_warning_start)
                & (core_df["timestamp"] < fail_time)
                & (core_df["label"] == 0)
            )
            df.loc[core_df[warning_mask].index, "label_3class"] = 2

    df["label_original"] = df["label"]
    df["label"] = df["label_3class"]
    df = df.drop(columns=["label_3class"])
    return df


@st.cache_data(show_spinner=False)
def load_and_prepare_data(path: str | None) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load the main dataset and create a 3-label version."""
    if not path:
        return None, None
    df_binary = load_dataframe(None, path)
    if df_binary is None:
        return None, None
    df_binary = ensure_timestamp(df_binary)
    df_3label = create_3label_dataset(df_binary.copy(), early_warning_days=15)
    return df_binary, df_3label


def _read_parquet_one_core(path: str, core_id: str) -> pd.DataFrame | None:
    """Read rows for one core when Parquet predicate pushdown applies (skips most row groups)."""
    try:
        df = pd.read_parquet(path, filters=[("core_id", "==", str(core_id))])
    except Exception:
        return None
    return df if df is not None and len(df) > 0 else None


@st.cache_data(show_spinner=False)
def load_core_ids(path: str | None) -> list[str] | None:
    """Load only core_id values for faster UI initialization."""
    if not path:
        return None
    resolved = _resolve_repo_data_path(path)

    try:
        if resolved and path.lower().endswith(".parquet"):
            df = pd.read_parquet(resolved, columns=["core_id"])
        elif resolved and path.lower().endswith(".csv"):
            df = pd.read_csv(resolved, usecols=["core_id"])
        else:
            df = None
    except Exception:
        df = None

    if df is None:
        df = load_dataframe(None, path)

    if df is None or "core_id" not in df.columns:
        return None

    return sorted(df["core_id"].astype(str).unique().tolist())


@st.cache_data(show_spinner=False)
def load_core_data(path: str | None, core_id: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return a single core's data (binary + 3-label). Avoids loading the full dataset when using Parquet."""
    if not path:
        return None, None
    resolved = _resolve_repo_data_path(path)
    if resolved is None and load_dataframe(None, path) is None:
        return None, None
    read_path = resolved if resolved else path
    cid = str(core_id)
    df_binary = None
    if read_path.lower().endswith(".parquet"):
        df_binary = _read_parquet_one_core(read_path, cid)
    if df_binary is None or len(df_binary) == 0:
        df = load_dataframe(None, path)
        if df is None or "core_id" not in df.columns:
            return None, None
        df_binary = df[df["core_id"].astype(str) == cid].copy()
    if df_binary is None or len(df_binary) == 0:
        return None, None
    df_binary = ensure_timestamp(df_binary)
    df_3label = create_3label_dataset(df_binary.copy(), early_warning_days=15)
    return df_binary, df_3label
