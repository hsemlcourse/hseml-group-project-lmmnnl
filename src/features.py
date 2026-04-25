"""Feature engineering for Google Play rating prediction."""

import numpy as np
import pandas as pd

CONTENT_RATING_ORDER = {
    "Everyone": 0,
    "Everyone 10+": 1,
    "Teen": 2,
    "Mature 17+": 3,
    "Adults only 18+": 4,
    "Unrated": 2,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Log-transform skewed count columns
    out["log_min_installs"] = np.log1p(out["minInstalls"])
    out["log_ratings"] = np.log1p(out["ratings"])

    # Rating accumulation speed (ratings per day since release)
    out["rating_velocity"] = out["ratings"] / (out["days_since_release"] + 1)

    # How often the app is updated relative to its age
    out["update_recency_ratio"] = out["days_since_update"] / (out["days_since_release"] + 1)

    # Combined monetisation flag
    out["monetisation_score"] = (
        out["offersIAP"].astype(int) + out["adSupported"].astype(int) + (out["price"] > 0).astype(int)
    )

    # Binary paid flag
    out["is_paid"] = (out["price"] > 0).astype(int)

    # Content rating ordinal encoding
    out["content_rating_enc"] = out["contentRating"].map(CONTENT_RATING_ORDER).fillna(2)

    return out


def get_feature_columns() -> list[str]:
    numeric = [
        "price",
        "minInstalls",
        "ratings",
        "description_len",
        "days_since_release",
        "days_since_update",
        "developer_app_count",
        "size_mb",
        "log_min_installs",
        "log_ratings",
        "rating_velocity",
        "update_recency_ratio",
        "monetisation_score",
        "is_paid",
        "content_rating_enc",
    ]
    binary = ["free", "offersIAP", "adSupported"]
    return numeric + binary
