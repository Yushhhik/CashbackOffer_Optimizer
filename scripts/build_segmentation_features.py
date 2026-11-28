
from pathlib import Path

import numpy as np
import pandas as pd

from src.segmentation_features import (
    build_behavioral_segmentation_features,
    build_uplift_segmentation_features,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

MODELS = {
    "v2": (
        "S-Learner-V2",
        "uplift_v2.parquet",
    ),
    "v3_c": (
        "S-Learner-V3-C",
        "uplift_v3_c.parquet",
    ),
}


def validate_and_save(
    data,
    filename,
    expected_users,
):
    assert len(data) == len(expected_users)

    assert not data["user_id"].duplicated().any()

    assert set(data["user_id"]) == expected_users

    assert not data.isna().any().any()

    features = data.drop(columns="user_id")

    assert np.isfinite(
        features.to_numpy(dtype=float)
    ).all()

    constants = [
        column
        for column in features.columns
        if features[column].nunique() <= 1
    ]

    print("\nFILE:", filename)
    print("Shape:", data.shape)
    print("Features:", len(features.columns))
    print("Constant features:", constants)

    print(
        features.describe().T[
            ["mean", "std", "min", "max"]
        ].round(3).to_string()
    )

    data.to_parquet(
        DATA / filename,
        index=False,
    )


def main():
    category_features = pd.read_parquet(
        DATA / "client_category_features.parquet"
    )

    behavioral_features = pd.read_parquet(
        DATA / "behavioral_features.parquet"
    )

    user_features = pd.read_parquet(
        DATA / "user_features.parquet"
    )

    monthly_base = pd.read_parquet(
        DATA / "monthly_base.parquet"
    )

    holdout = pd.read_parquet(
        DATA / "uplift_holdout.parquet",
        columns=[
            "user_id",
            "category_id",
            "model",
            "rate_pct",
            "cate_pred",
            "pred_spend_without_offer",
        ],
    )

    categories = pd.read_csv(
        RAW / "categories.csv",
        sep=";",
    )

    expected_users = set(
        user_features["user_id"]
    )

    print("EXPECTED USERS:", len(expected_users))

    behavioral = build_behavioral_segmentation_features(
        category_features,
        behavioral_features,
        user_features,
    )

    validate_and_save(
        behavioral,
        "segmentation_behavioral.parquet",
        expected_users,
    )

    for short_name, config in MODELS.items():
        model_name, filename = config

        print("\nMODEL:", model_name)

        historical = holdout.loc[
            holdout["model"] == model_name
        ].copy()

        assert not historical.empty

        historical = historical.groupby(
            ["user_id", "category_id", "rate_pct"],
            as_index=False,
        ).agg(
            cate_pred=("cate_pred", "mean"),
            pred_spend_without_offer=(
                "pred_spend_without_offer",
                "mean",
            ),
        )

        historical = historical.merge(
            categories[["category_id", "m_c"]],
            on="category_id",
            how="left",
            validate="many_to_one",
        )

        historical_features = (
            build_uplift_segmentation_features(
                historical,
                monthly_base,
            )
        )

        validate_and_save(
            historical_features,
            f"segmentation_uplift_{short_name}_q3.parquet",
            expected_users,
        )

        final_uplift = pd.read_parquet(
            DATA / filename
        )

        final_features = (
            build_uplift_segmentation_features(
                final_uplift,
                monthly_base,
            )
        )

        validate_and_save(
            final_features,
            f"segmentation_uplift_{short_name}_q4.parquet",
            expected_users,
        )

    print("\nSEGMENTATION FEATURES COMPLETED")


if __name__ == "__main__":
    main()
