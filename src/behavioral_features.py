
import numpy as np
import pandas as pd


KEYS = ["user_id", "category_id"]

BEHAVIORAL_FEATURE_COLUMNS = [
    "median_purchase_2024",
    "std_purchase_2024",
    "max_purchase_2024",
    "min_purchase_2024",
    "purchase_q25_2024",
    "purchase_q75_2024",
    "online_share_2024",
    "weekend_share_2024",
    "night_share_2024",
    "unique_merchants_2024",
    "unique_mcc_2024",
    "unique_cities_2024",
    "active_days_2024",
    "merchant_concentration_2024",
    "top_merchant_share_2024",
    "refund_share_2024",
    "user_total_spend_2024",
    "user_total_purchases_2024",
    "user_active_categories_2024",
    "user_avg_ticket_2024",
    "category_share_2024",
    "category_spend_rank_2024",
]


def safe_divide(numerator, denominator):
    return (
        numerator
        / denominator.replace(0, np.nan)
    ).fillna(0)


def load_transactions_2024(path):
    columns = [
        "user_id",
        "category_id",
        "ts",
        "amount_rub",
        "channel",
        "merchant_id",
        "merchant_city",
        "mcc",
        "error",
    ]

    parts = []

    for i, chunk in enumerate(
        pd.read_csv(
            path,
            sep=";",
            usecols=columns,
            chunksize=250000,
            dtype={
                "merchant_id": "string",
                "mcc": "string",
            },
        ),
        start=1,
    ):
        chunk = chunk.loc[
            chunk["ts"].str.startswith("2024", na=False)
            & (
                chunk["error"].isna()
                | chunk["error"].fillna("").str.strip().eq("")
            )
        ].copy()

        chunk["amount_rub"] = pd.to_numeric(
            chunk["amount_rub"],
            errors="coerce",
        )

        chunk["ts"] = pd.to_datetime(
            chunk["ts"],
            errors="coerce",
        )

        chunk = chunk.dropna(
            subset=KEYS + ["ts", "amount_rub"]
        )

        chunk = chunk.loc[
            chunk["amount_rub"] > 0
        ].copy()

        if not chunk.empty:
            parts.append(
                chunk.drop(columns="error")
            )

        print(f"Processed chunk: {i}")

    if not parts:
        raise ValueError("No transactions found for 2024")

    transactions = pd.concat(
        parts,
        ignore_index=True,
    )

    return transactions


def build_behavioral_features(
    transactions,
    category_features,
):
    data = transactions.copy()

    channels = (
        data["channel"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    data["is_online"] = channels.str.contains(
        "online|internet|e-commerce|ecommerce",
        regex=True,
    ).astype(int)

    data["is_weekend"] = (
        data["ts"].dt.dayofweek >= 5
    ).astype(int)

    data["is_night"] = (
        (data["ts"].dt.hour < 6)
        | (data["ts"].dt.hour >= 23)
    ).astype(int)

    data["purchase_date"] = (
        data["ts"].dt.normalize()
    )

    grouped = data.groupby(KEYS)

    stats = grouped.agg(
        median_purchase_2024=("amount_rub", "median"),
        std_purchase_2024=("amount_rub", "std"),
        max_purchase_2024=("amount_rub", "max"),
        min_purchase_2024=("amount_rub", "min"),
        online_share_2024=("is_online", "mean"),
        weekend_share_2024=("is_weekend", "mean"),
        night_share_2024=("is_night", "mean"),
        unique_merchants_2024=("merchant_id", "nunique"),
        unique_mcc_2024=("mcc", "nunique"),
        unique_cities_2024=("merchant_city", "nunique"),
        active_days_2024=("purchase_date", "nunique"),
    )

    stats["purchase_q25_2024"] = (
        grouped["amount_rub"].quantile(0.25)
    )

    stats["purchase_q75_2024"] = (
        grouped["amount_rub"].quantile(0.75)
    )

    stats = stats.reset_index()

    merchant_stats = (
        data.dropna(subset=["merchant_id"])
        .groupby(KEYS + ["merchant_id"])
        .size()
        .rename("purchase_count")
        .reset_index()
    )

    merchant_stats["merchant_share"] = (
        merchant_stats["purchase_count"]
        / merchant_stats.groupby(KEYS)[
            "purchase_count"
        ].transform("sum")
    )

    merchant_stats["share_squared"] = (
        merchant_stats["merchant_share"] ** 2
    )

    concentration = (
        merchant_stats.groupby(KEYS)
        .agg(
            merchant_concentration_2024=(
                "share_squared",
                "sum",
            ),
            top_merchant_share_2024=(
                "merchant_share",
                "max",
            ),
        )
        .reset_index()
    )

    result = category_features[
        KEYS + [
            "total_spend_2024",
            "total_purchases_2024",
            "total_refunds_2024",
        ]
    ].copy()

    result = result.merge(
        stats,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    result = result.merge(
        concentration,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    result["refund_share_2024"] = safe_divide(
        result["total_refunds_2024"],
        result["total_spend_2024"],
    )

    result["category_active"] = (
        result["total_purchases_2024"] > 0
    ).astype(int)

    user_stats = (
        result.groupby("user_id")
        .agg(
            user_total_spend_2024=(
                "total_spend_2024",
                "sum",
            ),
            user_total_purchases_2024=(
                "total_purchases_2024",
                "sum",
            ),
            user_active_categories_2024=(
                "category_active",
                "sum",
            ),
        )
        .reset_index()
    )

    user_stats["user_avg_ticket_2024"] = safe_divide(
        user_stats["user_total_spend_2024"],
        user_stats["user_total_purchases_2024"],
    )

    result = result.merge(
        user_stats,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    result["category_share_2024"] = safe_divide(
        result["total_spend_2024"],
        result["user_total_spend_2024"],
    )

    result["category_spend_rank_2024"] = (
        result.groupby("user_id")[
            "total_spend_2024"
        ].rank(
            method="min",
            ascending=False,
        )
    )

    result.loc[
        result["total_spend_2024"] == 0,
        "category_spend_rank_2024",
    ] = 0

    result[BEHAVIORAL_FEATURE_COLUMNS] = (
        result[BEHAVIORAL_FEATURE_COLUMNS]
        .fillna(0)
    )

    return result[
        KEYS + BEHAVIORAL_FEATURE_COLUMNS
    ]
