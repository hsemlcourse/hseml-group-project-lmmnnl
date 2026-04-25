"""Data cleaning and preparation pipeline for Google Play dataset."""

from datetime import datetime

import numpy as np
import pandas as pd

SEED = 42

# Columns we need at minimum; the rest are dropped
REQUIRED_COLS = [
    "appId",
    "genre",
    "price",
    "free",
    "offersIAP",
    "adSupported",
    "contentRating",
    "minInstalls",
    "ratings",
    "score",
    "description",
    "released",
    "updated",
    "developer",
    "size",
]


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    return df


def select_columns(df: pd.DataFrame) -> pd.DataFrame:
    available = [c for c in REQUIRED_COLS if c in df.columns]
    return df[available].copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Drop rows without a target
    df = df.dropna(subset=["score"])

    # Keep only apps with a meaningful number of ratings (unreliable otherwise)
    df = df[df["ratings"].fillna(0) >= 100]

    # Remove duplicate app entries
    if "appId" in df.columns:
        df = df.drop_duplicates(subset="appId")

    # Fix types
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["free"] = df["free"].fillna(True).astype(bool)
    df["offersIAP"] = df["offersIAP"].fillna(False).astype(bool)
    df["adSupported"] = df["adSupported"].fillna(False).astype(bool)
    df["minInstalls"] = pd.to_numeric(df["minInstalls"], errors="coerce").fillna(0).astype(int)
    df["ratings"] = pd.to_numeric(df["ratings"], errors="coerce").fillna(0).astype(int)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["score"])

    # Remove outliers: score must be in [1, 5]
    df = df[(df["score"] >= 1.0) & (df["score"] <= 5.0)]

    return df


def _parse_date_string(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def _parse_timestamp(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.to_datetime(numeric, unit="s", utc=True, errors="coerce")


def engineer_date_features(df: pd.DataFrame) -> pd.DataFrame:
    now = pd.Timestamp(datetime.utcnow(), tz="UTC")

    df["description_len"] = df["description"].fillna("").str.len()

    # released — строка вида "Apr 10, 2019"
    released = _parse_date_string(df["released"]) if "released" in df.columns else pd.Series(pd.NaT, index=df.index)
    # updated — Unix timestamp (число секунд)
    updated = _parse_timestamp(df["updated"]) if "updated" in df.columns else pd.Series(pd.NaT, index=df.index)

    df["days_since_release"] = (now - released).dt.days.fillna(365).clip(lower=1).astype(int)
    df["days_since_update"] = (now - updated).dt.days.fillna(30).clip(lower=0).astype(int)

    # Count apps per developer as a proxy for developer experience
    if "developer" in df.columns:
        dev_counts = df["developer"].map(df["developer"].value_counts())
        df["developer_app_count"] = dev_counts.fillna(1).astype(int)
    else:
        df["developer_app_count"] = 1

    # Parse size to MB
    if "size" in df.columns:
        df["size_mb"] = _parse_size(df["size"])
    else:
        df["size_mb"] = np.nan

    return df


def _parse_size(series: pd.Series) -> pd.Series:
    def _convert(val):
        if pd.isna(val):
            return np.nan
        val = str(val).strip().upper().replace(",", "")
        if "M" in val:
            return float(val.replace("M", ""))
        if "K" in val:
            return float(val.replace("K", "")) / 1024
        if "G" in val:
            return float(val.replace("G", "")) * 1024
        return np.nan

    return series.apply(_convert)


def run_pipeline(path: str) -> pd.DataFrame:
    df = load_raw(path)
    df = select_columns(df)
    df = clean(df)
    df = engineer_date_features(df)
    return df
