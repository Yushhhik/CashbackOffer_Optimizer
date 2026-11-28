
import numpy as np
import pandas as pd


RECENT_FEATURE_COLUMNS = [
    "spend_last_1m",
    "spend_last_3m",
    "spend_last_6m",
    "purchases_last_3m",
    "purchases_last_6m",
    "active_months_last_6m",
    "avg_ticket_last_3m",
    "months_since_purchase",
    "spend_trend",
    "spend_growth_vs_2024",
    "user_spend_last_3m",
    "user_purchases_last_3m",
    "category_share_last_3m",
    "active_categories_last_3m",
    "offers_last_3m",
    "avg_offer_rate_last_3m",
]


def build_recent_features(
    monthly_spend,
    category_features,
    offers,
    cutoff
):
    cutoff = pd.Period(cutoff, freq="M")

    keys = ["user_id", "category_id"]

    data = monthly_spend.copy()

    data["period"] = pd.PeriodIndex(
        data["month"],
        freq="M"
    )

    history = data.loc[
        data["period"] < cutoff
    ].copy()

    result = category_features[
        keys + ["avg_monthly_spend_2024"]
    ].copy()

    for window in [1, 3, 6]:
        recent = history.loc[
            history["period"] >= cutoff - window
        ]

        stats = (
            recent.groupby(keys)
            .agg(
                spend=("spend_rub", "sum"),
                purchases=("purchase_count", "sum")
            )
            .reset_index()
            .rename(columns={
                "spend": f"spend_last_{window}m",
                "purchases": f"purchases_last_{window}m"
            })
        )

        result = result.merge(
            stats,
            on=keys,
            how="left",
            validate="one_to_one"
        )

    last_six = history.loc[
        history["period"] >= cutoff - 6
    ]

    activity = (
        last_six.loc[
            last_six["purchase_count"] > 0
        ]
        .groupby(keys)
        .size()
        .rename("active_months_last_6m")
        .reset_index()
    )

    result = result.merge(
        activity,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    last_purchase = (
        history.loc[
            history["purchase_count"] > 0
        ]
        .groupby(keys)["period"]
        .max()
        .rename("last_purchase")
        .reset_index()
    )

    last_purchase["months_since_purchase"] = (
        cutoff.ordinal
        - last_purchase["last_purchase"].astype("int64")
    )

    result = result.merge(
        last_purchase[
            keys + ["months_since_purchase"]
        ],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    history_length = (
        cutoff.ordinal
        - pd.Period("2024-01", freq="M").ordinal
    )

    result["months_since_purchase"] = (
        result["months_since_purchase"]
        .fillna(history_length + 1)
    )

    result = result.fillna(0)

    result["avg_ticket_last_3m"] = (
        result["spend_last_3m"]
        / result["purchases_last_3m"].replace(0, np.nan)
    ).fillna(0)

    previous_three = (
        result["spend_last_6m"]
        - result["spend_last_3m"]
    )

    result["spend_trend"] = np.log1p(
        result["spend_last_3m"]
    ) - np.log1p(
        previous_three.clip(lower=0)
    )

    result["spend_growth_vs_2024"] = (
        np.log1p(result["spend_last_3m"] / 3)
        - np.log1p(result["avg_monthly_spend_2024"])
    )

    result["category_active"] = (
        result["purchases_last_3m"] > 0
    ).astype(int)

    user_stats = (
        result.groupby("user_id")
        .agg(
            user_spend_last_3m=("spend_last_3m", "sum"),
            user_purchases_last_3m=(
                "purchases_last_3m", "sum"
            ),
            active_categories_last_3m=(
                "category_active", "sum"
            )
        )
        .reset_index()
    )

    result = result.merge(
        user_stats,
        on="user_id",
        how="left",
        validate="many_to_one"
    )

    result["category_share_last_3m"] = (
        result["spend_last_3m"]
        / result["user_spend_last_3m"].replace(0, np.nan)
    ).fillna(0)

    offer_history = offers.copy()

    offer_history["period"] = pd.PeriodIndex(
        offer_history["month"],
        freq="M"
    )

    offer_history = offer_history.loc[
        offer_history["period"].ge(cutoff - 3)
        & offer_history["period"].lt(cutoff)
    ]

    offer_stats = (
        offer_history.groupby(keys)
        .agg(
            offers_last_3m=("rate_pct", "size"),
            avg_offer_rate_last_3m=("rate_pct", "mean")
        )
        .reset_index()
    )

    result = result.merge(
        offer_stats,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    result[RECENT_FEATURE_COLUMNS] = (
        result[RECENT_FEATURE_COLUMNS].fillna(0)
    )

    result["snapshot_month"] = str(cutoff)

    return result[
        keys + ["snapshot_month"] + RECENT_FEATURE_COLUMNS
    ]


def attach_recent_features(data, recent_features):
    result = data.copy()

    periods = pd.PeriodIndex(
        result["month"],
        freq="M"
    )

    result["snapshot_month"] = (
        periods.asfreq("Q")
        .asfreq("M", how="start")
        .astype(str)
    )

    result = result.merge(
        recent_features,
        on=[
            "user_id",
            "category_id",
            "snapshot_month"
        ],
        how="left",
        validate="many_to_one"
    )

    assert len(result) == len(data)

    assert not result[
        RECENT_FEATURE_COLUMNS
    ].isna().any().any()

    return result
