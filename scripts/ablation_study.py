
from pathlib import Path

import numpy as np
import pandas as pd

from src.uplift import (
    CustomSLearner,
    evaluate_model,
    predict_uplift,
)

from src.behavioral_features import (
    BEHAVIORAL_FEATURE_COLUMNS,
)

from src.response_features import (
    RESPONSE_FEATURE_COLUMNS,
)

from src.seasonal_features import (
    SEASONAL_FEATURE_COLUMNS,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

KEYS = ["user_id", "category_id", "month"]

RATES = [1, 2, 3, 5, 7, 10]

EXPERIMENTS = {
    "S-Learner-V3-A": (
        BEHAVIORAL_FEATURE_COLUMNS,
        "uplift_v3_a.parquet",
    ),
    "S-Learner-V3-B": (
        RESPONSE_FEATURE_COLUMNS,
        "uplift_v3_b.parquet",
    ),
    "S-Learner-V3-C": (
        SEASONAL_FEATURE_COLUMNS,
        "uplift_v3_c.parquet",
    ),
}


def build_holdout(model, validation, name):
    base = validation.copy()

    base["observed_rate"] = base["rate_pct"]

    control = base.copy()
    control["rate_pct"] = 0

    base["pred_spend_without_offer"] = (
        model.predict(control)
    )

    parts = []

    for rate in RATES:
        selected = base.loc[
            base["r_max_pct"] >= rate
        ].copy()

        selected["rate_pct"] = rate

        selected["pred_spend_with_offer"] = (
            model.predict(selected)
        )

        selected["cate_pred"] = (
            selected["pred_spend_with_offer"]
            - selected["pred_spend_without_offer"]
        )

        selected["model"] = name

        parts.append(
            selected[
                KEYS
                + [
                    "observed_rate",
                    "target_spend",
                    "same_month_spend_2024",
                    "active_months_2024",
                    "model",
                    "rate_pct",
                    "pred_spend_without_offer",
                    "pred_spend_with_offer",
                    "cate_pred",
                ]
            ]
        )

    result = pd.concat(
        parts,
        ignore_index=True,
    )

    assert not result.duplicated(
        KEYS + ["model", "rate_pct"]
    ).any()

    assert not result.isna().any().any()

    return result


def main():
    print("1. LOADING DATA")

    training = pd.read_parquet(
        DATA / "training_data_v3.parquet"
    )

    prediction = pd.read_parquet(
        DATA / "prediction_data_v3.parquet"
    )

    categories = pd.read_csv(
        RAW / "categories.csv",
        sep=";",
    )

    train = training.loc[
        training["month"] < "2025-07"
    ].copy()

    validation = training.loc[
        training["month"] >= "2025-07"
    ].copy()

    if "r_max_pct" not in validation.columns:
        validation = validation.merge(
            categories[
                ["category_id", "r_max_pct"]
            ],
            on="category_id",
            how="left",
            validate="many_to_one",
        )

    reference = pd.read_parquet(
        DATA / "uplift_v2.parquet"
    )

    reference_keys = reference[
        ["user_id", "category_id", "rate_pct"]
    ].sort_values(
        ["user_id", "category_id", "rate_pct"]
    ).reset_index(drop=True)

    metrics_parts = []
    holdout_parts = []
    importance_parts = []

    for name, config in EXPERIMENTS.items():
        extra_features, filename = config

        print("\n" + "=" * 60)
        print("EXPERIMENT:", name)
        print("=" * 60)

        model = CustomSLearner(extra_features)

        print("Features:", len(model.features))
        print("Training rows:", len(train))
        print("Validation rows:", len(validation))

        model.fit(train)

        metrics = evaluate_model(
            model,
            validation,
            name,
        )

        metrics = pd.DataFrame(metrics)

        metrics["model"] = name
        metrics["feature_count"] = len(
            model.features
        )

        print("\nVALIDATION METRICS")

        print(
            metrics.round(2).to_string(
                index=False
            )
        )

        metrics_parts.append(metrics)

        holdout = build_holdout(
            model,
            validation,
            name,
        )

        holdout_parts.append(holdout)

        print("Holdout:", holdout.shape)

        importance = model.feature_importance()

        importance = pd.DataFrame(importance)
        importance["model"] = name

        importance_parts.append(importance)

        print("\nTRAINING FINAL MODEL")

        final_model = CustomSLearner(
            extra_features
        )

        final_model.fit(training)

        uplift = predict_uplift(
            final_model,
            prediction,
        )

        assert len(uplift) == len(reference)

        assert not uplift.duplicated(
            ["user_id", "category_id", "rate_pct"]
        ).any()

        assert not uplift.isna().any().any()

        assert np.isfinite(
            uplift[
                [
                    "cate_pred",
                    "pred_spend_without_offer",
                    "m_c",
                ]
            ].to_numpy(dtype=float)
        ).all()

        current_keys = uplift[
            ["user_id", "category_id", "rate_pct"]
        ].sort_values(
            ["user_id", "category_id", "rate_pct"]
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            current_keys,
            reference_keys,
            check_dtype=False,
        )

        uplift.to_parquet(
            DATA / filename,
            index=False,
        )

        print("\nUPLIFT BY RATE")

        print(
            uplift.groupby("rate_pct")[
                "cate_pred"
            ].agg(
                ["mean", "median", "min", "max"]
            ).round(2).to_string()
        )

        print("Saved:", filename)

    print("\n2. SAVING METRICS")

    metrics = pd.concat(
        metrics_parts,
        ignore_index=True,
    )

    metrics.to_parquet(
        DATA / "ablation_metrics.parquet",
        index=False,
    )

    importance = pd.concat(
        importance_parts,
        ignore_index=True,
    )

    importance.to_parquet(
        DATA / "ablation_feature_importance.parquet",
        index=False,
    )

    print("\n3. UPDATING HOLDOUT")

    old_holdout = pd.read_parquet(
        DATA / "uplift_holdout.parquet"
    )

    old_holdout = old_holdout.loc[
        ~old_holdout["model"].isin(
            EXPERIMENTS.keys()
        )
    ]

    combined = pd.concat(
        [old_holdout] + holdout_parts,
        ignore_index=True,
    )

    assert not combined.duplicated(
        KEYS + ["model", "rate_pct"]
    ).any()

    combined.to_parquet(
        DATA / "uplift_holdout.parquet",
        index=False,
    )

    print("Holdout shape:", combined.shape)

    print("\n4. FINAL COMPARISON")

    print(
        metrics.loc[
            metrics["group"].isin(
                ["all", "with_offer", "rate_1"]
            )
        ].round(2).to_string(index=False)
    )

    print("\nABLATION STUDY COMPLETED")


if __name__ == "__main__":
    main()
