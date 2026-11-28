
from pathlib import Path

import numpy as np
import pandas as pd

from src.response_features import (
    RESPONSE_FEATURE_COLUMNS,
    prepare_response_history,
    build_response_features,
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

SNAPSHOTS = [
    "2025-01",
    "2025-04",
    "2025-07",
    "2025-10",
]


def main():
    monthly_spend = pd.read_parquet(
        DATA / "monthly_spend.parquet"
    )

    category_features = pd.read_parquet(
        DATA / "client_category_features.parquet"
    )

    offers = pd.read_csv(
        RAW / "offers_log.csv",
        sep=";",
    )

    history = prepare_response_history(
        monthly_spend,
        offers,
    )

    print("Historical observations:", len(history))

    parts = []

    for cutoff in SNAPSHOTS:
        print(f"\nBuilding snapshot: {cutoff}")

        features = build_response_features(
            history,
            category_features,
            cutoff,
        )

        assert len(features) == len(category_features)

        assert not features[
            RESPONSE_FEATURE_COLUMNS
        ].isna().any().any()

        assert np.isfinite(
            features[
                RESPONSE_FEATURE_COLUMNS
            ].to_numpy(dtype=float)
        ).all()

        print("Shape:", features.shape)

        print(
            features[
                RESPONSE_FEATURE_COLUMNS
            ].mean().round(3).to_string()
        )

        parts.append(features)

    result = pd.concat(
        parts,
        ignore_index=True,
    )

    assert not result.duplicated(
        [
            "user_id",
            "category_id",
            "snapshot_month",
        ]
    ).any()

    assert len(result) == (
        len(category_features) * len(SNAPSHOTS)
    )

    print("\nFINAL DIAGNOSTICS")
    print("Shape:", result.shape)

    print(
        "New features:",
        len(RESPONSE_FEATURE_COLUMNS),
    )

    print(
        "Missing values:",
        result.isna().sum().sum(),
    )

    diagnostics = pd.DataFrame({
        "mean": result[
            RESPONSE_FEATURE_COLUMNS
        ].mean(),
        "std": result[
            RESPONSE_FEATURE_COLUMNS
        ].std(),
        "min": result[
            RESPONSE_FEATURE_COLUMNS
        ].min(),
        "max": result[
            RESPONSE_FEATURE_COLUMNS
        ].max(),
        "unique": result[
            RESPONSE_FEATURE_COLUMNS
        ].nunique(),
        "zero_pct": (
            result[
                RESPONSE_FEATURE_COLUMNS
            ].eq(0).mean() * 100
        ),
    })

    print(
        diagnostics.round(3).to_string()
    )

    print("\nCLIENT 0 EXAMPLE")

    print(
        result.loc[
            result["user_id"].eq(0)
            & result["category_id"].eq(1)
        ].round(3).to_string(index=False)
    )

    path = DATA / "response_features.parquet"

    result.to_parquet(
        path,
        index=False,
    )

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
