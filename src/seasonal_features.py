
import numpy as np
import pandas as pd


SEASONAL_FEATURE_COLUMNS = [
    "month_sin",
    "month_cos",
    "days_in_month",
    "is_december",
    "same_quarter_spend_2024",
    "same_quarter_share_2024",
    "same_month_spend_ratio",
    "category_month_seasonality",
    "category_quarter_seasonality",
    "user_same_month_spend_2024",
    "category_same_month_share",
    "category_month_activity_share",
]


def safe_divide(numerator, denominator):
    return (
        numerator
        / denominator.replace(0, np.nan)
    ).fillna(0)


def build_seasonal_features(monthly_spend):
    history = monthly_spend.loc[
        monthly_spend["month"].str.startswith("2024")
    ].copy()

    history["month_num"] = (
        history["month"].str[-2:].astype(int)
    )

    history["quarter"] = (
        (history["month_num"] - 1) // 3 + 1
    )

    keys = ["user_id", "category_id"]

    history["annual_spend"] = (
        history.groupby(keys)["spend_rub"]
        .transform("sum")
    )

    history["same_quarter_spend_2024"] = (
        history.groupby(keys + ["quarter"])[
            "spend_rub"
        ].transform("sum")
    )

    history["same_quarter_share_2024"] = safe_divide(
        history["same_quarter_spend_2024"],
        history["annual_spend"],
    )

    history["same_month_spend_ratio"] = safe_divide(
        history["spend_rub"],
        history["annual_spend"] / 12,
    )

    history["user_same_month_spend_2024"] = (
        history.groupby(
            ["user_id", "month_num"]
        )["spend_rub"].transform("sum")
    )

    history["category_same_month_share"] = safe_divide(
        history["spend_rub"],
        history["user_same_month_spend_2024"],
    )

    history["is_active"] = (
        history["purchase_count"] > 0
    ).astype(int)

    category_month = (
        history.groupby(
            ["category_id", "month_num"]
        )
        .agg(
            category_month_spend=(
                "spend_rub", "sum"
            ),
            category_month_activity_share=(
                "is_active", "mean"
            ),
        )
        .reset_index()
    )

    category_month["category_month_seasonality"] = (
        safe_divide(
            category_month["category_month_spend"],
            category_month.groupby("category_id")[
                "category_month_spend"
            ].transform("mean"),
        )
    )

    category_quarter = (
        history.groupby(
            ["category_id", "quarter"]
        )["spend_rub"]
        .sum()
        .rename("category_quarter_spend")
        .reset_index()
    )

    category_quarter[
        "category_quarter_seasonality"
    ] = safe_divide(
        category_quarter["category_quarter_spend"],
        category_quarter.groupby("category_id")[
            "category_quarter_spend"
        ].transform("mean"),
    )

    history = history.merge(
        category_month[
            [
                "category_id",
                "month_num",
                "category_month_seasonality",
                "category_month_activity_share",
            ]
        ],
        on=["category_id", "month_num"],
        validate="many_to_one",
    )

    history = history.merge(
        category_quarter[
            [
                "category_id",
                "quarter",
                "category_quarter_seasonality",
            ]
        ],
        on=["category_id", "quarter"],
        validate="many_to_one",
    )

    history["month_sin"] = np.sin(
        2 * np.pi * (history["month_num"] - 1) / 12
    )

    history["month_cos"] = np.cos(
        2 * np.pi * (history["month_num"] - 1) / 12
    )

    periods = pd.PeriodIndex(
        "2025-" + history["month_num"]
        .astype(str).str.zfill(2),
        freq="M",
    )

    history["days_in_month"] = periods.days_in_month

    history["is_december"] = (
        history["month_num"] == 12
    ).astype(int)

    return history[
        keys
        + ["month_num"]
        + SEASONAL_FEATURE_COLUMNS
    ]
