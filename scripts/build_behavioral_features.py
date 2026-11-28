
from pathlib import Path

import numpy as np
import pandas as pd

from src.behavioral_features import (
    BEHAVIORAL_FEATURE_COLUMNS,
    load_transactions_2024,
    build_behavioral_features,
)


ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
DATA = ROOT / "data" / "processed"


def main():
    print("1. LOADING TRANSACTIONS")

    transactions = load_transactions_2024(
        RAW / "transactions.csv"
    )

    print("\nTransactions:", len(transactions))
    print("Users:", transactions["user_id"].nunique())
    print(
        "Date range:",
        transactions["ts"].min(),
        transactions["ts"].max(),
    )

    print("\nPayment channels:")
    print(
        transactions["channel"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n2. LOADING CATEGORY FEATURES")

    category_features = pd.read_parquet(
        DATA / "client_category_features.parquet"
    )

    print("\n3. BUILDING BEHAVIORAL FEATURES")

    features = build_behavioral_features(
        transactions,
        category_features,
    )

    assert len(features) == len(category_features)

    assert not features.duplicated(
        ["user_id", "category_id"]
    ).any()

    assert not features.isna().any().any()

    assert np.isfinite(
        features[
            BEHAVIORAL_FEATURE_COLUMNS
        ].to_numpy(dtype=float)
    ).all()

    share_columns = [
        "online_share_2024",
        "weekend_share_2024",
        "night_share_2024",
        "merchant_concentration_2024",
        "top_merchant_share_2024",
        "category_share_2024",
    ]

    for column in share_columns:
        assert features[column].between(
            0,
            1 + 1e-9,
        ).all(), column

    print("\n4. FEATURE DIAGNOSTICS")

    print("Shape:", features.shape)
    print("New features:", len(BEHAVIORAL_FEATURE_COLUMNS))

    diagnostics = pd.DataFrame({
        "mean": features[
            BEHAVIORAL_FEATURE_COLUMNS
        ].mean(),
        "std": features[
            BEHAVIORAL_FEATURE_COLUMNS
        ].std(),
        "min": features[
            BEHAVIORAL_FEATURE_COLUMNS
        ].min(),
        "max": features[
            BEHAVIORAL_FEATURE_COLUMNS
        ].max(),
        "unique": features[
            BEHAVIORAL_FEATURE_COLUMNS
        ].nunique(),
        "zero_pct": (
            features[
                BEHAVIORAL_FEATURE_COLUMNS
            ].eq(0).mean() * 100
        ),
    })

    print(
        diagnostics.round(3).to_string()
    )

    constant_features = diagnostics.loc[
        diagnostics["unique"] <= 1
    ].index.tolist()

    print(
        "\nConstant features:",
        constant_features,
    )

    print("\n5. EXAMPLE")

    print(
        features.head(5)
        .round(3)
        .to_string(index=False)
    )

    path = DATA / "behavioral_features.parquet"

    features.to_parquet(
        path,
        index=False,
    )

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
