
import numpy as np
import pandas as pd


KEYS = ["user_id", "category_id"]

RESPONSE_FEATURE_COLUMNS = [
    "historical_offer_count",
    "historical_control_months",
    "historical_avg_offer_rate",
    "historical_treated_spend",
    "historical_control_spend",
    "historical_response",
    "historical_relative_response",
    "historical_positive_response_share",
    "months_since_last_offer",
    "historical_cashback_received",
    "historical_cashback_rate",
    "user_historical_offer_count",
    "user_historical_response",
    "user_positive_response_share",
    "category_historical_response",
    "category_historical_offer_count",
]


def safe_divide(numerator, denominator):
    return (
        numerator
        / denominator.replace(0, np.nan)
    ).fillna(0)


def prepare_response_history(monthly_spend, offers):
    history = monthly_spend.copy()

    history["month_num"] = (
        history["month"].str[-2:].astype(int)
    )

    previous_year = history.loc[
        history["month"].str.startswith("2024"),
        KEYS + ["month_num", "spend_rub"],
    ].rename(
        columns={
            "spend_rub": "same_month_spend_2024"
        }
    )

    history = history.loc[
        history["month"].str.startswith("2025")
    ].copy()

    history = history.merge(
        previous_year,
        on=KEYS + ["month_num"],
        how="left",
        validate="many_to_one",
    )

    history = history.merge(
        offers[
            KEYS + ["month", "rate_pct"]
        ],
        on=KEYS + ["month"],
        how="left",
        validate="one_to_one",
    )

    history["rate_pct"] = (
        history["rate_pct"].fillna(0)
    )

    history["period"] = pd.PeriodIndex(
        history["month"],
        freq="M",
    )

    history["spend_change"] = (
        history["spend_rub"]
        - history["same_month_spend_2024"]
    )

    history["positive_response"] = (
        history["spend_change"] > 0
    ).astype(int)

    return history


def build_response_features(
    history,
    category_features,
    cutoff,
):
    cutoff = pd.Period(cutoff, freq="M")

    result = category_features[
        KEYS + ["avg_monthly_spend_2024"]
    ].copy()

    past = history.loc[
        history["period"] < cutoff
    ].copy()

    treated = past.loc[
        past["rate_pct"] > 0
    ].copy()

    control = past.loc[
        past["rate_pct"] == 0
    ].copy()

    treated_stats = (
        treated.groupby(KEYS)
        .agg(
            historical_offer_count=(
                "rate_pct", "size"
            ),
            historical_avg_offer_rate=(
                "rate_pct", "mean"
            ),
            historical_treated_spend=(
                "spend_rub", "mean"
            ),
            treated_spend_change=(
                "spend_change", "mean"
            ),
            historical_positive_response_share=(
                "positive_response", "mean"
            ),
            last_offer=("period", "max"),
        )
        .reset_index()
    )

    control_stats = (
        control.groupby(KEYS)
        .agg(
            historical_control_months=(
                "rate_pct", "size"
            ),
            historical_control_spend=(
                "spend_rub", "mean"
            ),
            control_spend_change=(
                "spend_change", "mean"
            ),
        )
        .reset_index()
    )

    cashback_stats = (
        past.groupby(KEYS)
        .agg(
            historical_cashback_received=(
                "cashback_rub", "sum"
            ),
            historical_total_spend=(
                "spend_rub", "sum"
            ),
        )
        .reset_index()
    )

    result = result.merge(
        treated_stats,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    result = result.merge(
        control_stats,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    result = result.merge(
        cashback_stats,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    result["months_since_last_offer"] = (
        cutoff.ordinal
        - result["last_offer"].astype("int64")
    ).where(
        result["last_offer"].notna(),
        cutoff.ordinal
        - pd.Period("2025-01", freq="M").ordinal
        + 1,
    )

    result = result.drop(columns="last_offer")

    result = result.fillna(0)

    result["historical_response"] = (
        result["treated_spend_change"]
        - result["control_spend_change"]
    )

    has_comparison = (
        result["historical_offer_count"].gt(0)
        & result["historical_control_months"].gt(0)
    )

    result.loc[
        ~has_comparison,
        "historical_response",
    ] = 0

    reliability = (
        result["historical_offer_count"]
        / (result["historical_offer_count"] + 3)
    )

    result["historical_response"] *= reliability

    result["historical_relative_response"] = (
        result["historical_response"]
        / (result["avg_monthly_spend_2024"] + 100)
    )

    result["historical_cashback_rate"] = safe_divide(
        result["historical_cashback_received"],
        result["historical_total_spend"],
    )

    control_reference = (
        control.groupby(
            ["category_id", "month"]
        )["spend_change"]
        .mean()
        .rename("reference_change")
        .reset_index()
    )

    adjusted = treated.merge(
        control_reference,
        on=["category_id", "month"],
        how="left",
        validate="many_to_one",
    ).dropna(
        subset=["reference_change"]
    )

    adjusted["adjusted_response"] = (
        adjusted["spend_change"]
        - adjusted["reference_change"]
    )

    user_stats = (
        adjusted.groupby("user_id")
        .agg(
            user_historical_offer_count=(
                "rate_pct", "size"
            ),
            user_historical_response=(
                "adjusted_response", "mean"
            ),
            user_positive_response_share=(
                "positive_response", "mean"
            ),
        )
        .reset_index()
    )

    category_stats = (
        adjusted.groupby("category_id")
        .agg(
            category_historical_response=(
                "adjusted_response", "mean"
            ),
            category_historical_offer_count=(
                "rate_pct", "size"
            ),
        )
        .reset_index()
    )

    user_stats["user_historical_response"] *= (
        user_stats["user_historical_offer_count"]
        / (
            user_stats["user_historical_offer_count"]
            + 10
        )
    )

    category_stats["category_historical_response"] *= (
        category_stats[
            "category_historical_offer_count"
        ]
        / (
            category_stats[
                "category_historical_offer_count"
            ] + 30
        )
    )

    result = result.merge(
        user_stats,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    result = result.merge(
        category_stats,
        on="category_id",
        how="left",
        validate="many_to_one",
    )

    result[RESPONSE_FEATURE_COLUMNS] = (
        result[RESPONSE_FEATURE_COLUMNS]
        .fillna(0)
    )

    result["snapshot_month"] = str(cutoff)

    return result[
        KEYS
        + ["snapshot_month"]
        + RESPONSE_FEATURE_COLUMNS
    ]
