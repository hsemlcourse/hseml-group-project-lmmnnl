"""Basic smoke tests for the preprocessing and feature pipelines."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import build_features, get_feature_columns
from src.preprocessing import _parse_size, clean


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame(
        {
            "appId": [f"com.app.{i}" for i in range(n)],
            "genre": rng.choice(["GAME", "TOOLS", "EDUCATION"], n),
            "price": np.where(rng.random(n) < 0.9, 0.0, 2.99),
            "free": rng.random(n) < 0.9,
            "offersIAP": rng.random(n) < 0.6,
            "adSupported": rng.random(n) < 0.5,
            "contentRating": rng.choice(["Everyone", "Teen", "Mature 17+"], n),
            "minInstalls": rng.integers(1000, 10_000_000, n),
            "ratings": rng.integers(100, 100_000, n),
            "score": np.clip(rng.normal(4.2, 0.4, n), 1.0, 5.0).round(1),
            "description_len": rng.integers(200, 3000, n),
            "days_since_release": rng.integers(30, 2000, n),
            "days_since_update": rng.integers(0, 365, n),
            "developer_app_count": rng.integers(1, 50, n),
            "size_mb": rng.uniform(1, 200, n),
        }
    )


def test_clean_removes_no_score(sample_df):
    sample_df.loc[0, "score"] = None
    cleaned = clean(sample_df)
    assert cleaned["score"].isna().sum() == 0


def test_clean_removes_low_ratings(sample_df):
    sample_df.loc[:5, "ratings"] = 10
    cleaned = clean(sample_df)
    assert (cleaned["ratings"] < 100).sum() == 0


def test_clean_removes_duplicates(sample_df):
    doubled = pd.concat([sample_df, sample_df.iloc[:5]])
    cleaned = clean(doubled)
    assert cleaned["appId"].nunique() == cleaned.shape[0]


def test_build_features_adds_columns(sample_df):
    df_out = build_features(sample_df)
    for col in ["log_min_installs", "log_ratings", "rating_velocity", "monetisation_score", "is_paid"]:
        assert col in df_out.columns, f"Missing: {col}"


def test_build_features_no_nan_in_engineered(sample_df):
    df_out = build_features(sample_df)
    for col in ["log_min_installs", "log_ratings", "is_paid", "content_rating_enc"]:
        assert df_out[col].isna().sum() == 0, f"NaN in {col}"


def test_parse_size():
    assert _parse_size(pd.Series(["10M", "512K", "1G", None])).tolist()[:3] == pytest.approx(
        [10.0, 0.5, 1024.0], abs=0.01
    )


def test_get_feature_columns_returns_list():
    cols = get_feature_columns()
    assert isinstance(cols, list)
    assert len(cols) > 10
