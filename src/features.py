import numpy as np
import pandas as pd

from src.io_utils import (
    iter_transaction_chunks,
    clean_transactions,
)


def aggregate_transactions(categories):
    eligible_ids = categories.loc[
        categories["eligible"] == 1,
        "category_id"
    ]

    base_parts = []
    monthly_parts = []

    keys = ["user_id", "category_id", "month"]

    for i, chunk in enumerate(
        iter_transaction_chunks(),
        start=1
    ):
        base = chunk.loc[
            (chunk["year"] == 2024)
            & (chunk["amount_rub"] > 0)
            & (chunk["category_id"].isin(eligible_ids))
        ]

        base_part = (
            base.groupby(["user_id", "category_id"])
            ["amount_rub"]
            .sum()
        )

        base_parts.append(base_part)

        clean = clean_transactions(chunk)

        clean = clean.loc[
            clean["month"].between("2024-01", "2025-09")
        ].copy()

        clean["spend_rub"] = (
            clean["amount_rub"].clip(lower=0)
        )

        clean["refund_rub"] = (
            -clean["amount_rub"].clip(upper=0)
        )

        clean["purchase_count"] = (
            clean["amount_rub"] > 0
        ).astype(int)

        monthly_part = clean.groupby(keys).agg(
            spend_rub=("spend_rub", "sum"),
            refund_rub=("refund_rub", "sum"),
            purchase_count=("purchase_count", "sum"),
            cashback_rub=("cashback_rub", "sum"),
        )

        monthly_parts.append(monthly_part)

        print(f"Обработан блок {i}")

    monthly_base = (
        pd.concat(base_parts)
        .groupby(level=[0, 1])
        .sum()
        .div(12)
        .rename("monthly_base")
        .reset_index()
    )

    monthly_spend = (
        pd.concat(monthly_parts)
        .groupby(level=[0, 1, 2])
        .sum()
        .reset_index()
    )

    return monthly_base, monthly_spend


def complete_monthly_base(monthly_base, users, categories):
    eligible_ids = categories.loc[
        categories["eligible"] == 1,
        "category_id"
    ]

    index = pd.MultiIndex.from_product(
        [
            users["user_id"].unique(),
            eligible_ids.unique(),
        ],
        names=["user_id", "category_id"]
    )

    return (
        monthly_base
        .set_index(["user_id", "category_id"])
        .reindex(index, fill_value=0)
        .reset_index()
    )


def complete_monthly_spend(monthly_spend, users, categories):
    months = pd.period_range(
        start="2024-01",
        end="2025-09",
        freq="M"
    ).astype(str)

    index = pd.MultiIndex.from_product(
        [
            users["user_id"].unique(),
            categories["category_id"].unique(),
            months,
        ],
        names=["user_id", "category_id", "month"]
    )

    result = (
        monthly_spend
        .set_index(["user_id", "category_id", "month"])
        .reindex(index, fill_value=0)
        .reset_index()
    )

    result["purchase_count"] = (
        result["purchase_count"].astype(int)
    )

    return result


def build_category_features(monthly_spend):
    history = monthly_spend.loc[
        monthly_spend["month"].str.startswith("2024")
    ].copy()

    history["active_month"] = (
        history["purchase_count"] > 0
    ).astype(int)

    features = (
        history.groupby(["user_id", "category_id"])
        .agg(
            total_spend_2024=("spend_rub", "sum"),
            avg_monthly_spend_2024=("spend_rub", "mean"),
            std_monthly_spend_2024=("spend_rub", "std"),
            max_monthly_spend_2024=("spend_rub", "max"),
            total_purchases_2024=("purchase_count", "sum"),
            avg_monthly_purchases_2024=("purchase_count", "mean"),
            active_months_2024=("active_month", "sum"),
            total_refunds_2024=("refund_rub", "sum"),
        )
        .reset_index()
    )

    features["avg_purchase_rub_2024"] = (
        features["total_spend_2024"]
        / features["total_purchases_2024"].replace(0, np.nan)
    ).fillna(0)

    features["spend_volatility_2024"] = (
        features["std_monthly_spend_2024"]
        / features["avg_monthly_spend_2024"].replace(0, np.nan)
    ).fillna(0)

    history["month_num"] = (
        history["month"].str[-2:].astype(int)
    )

    history["quarter"] = (
        (history["month_num"] - 1) // 3 + 1
    )

    quarterly = history.pivot_table(
        index=["user_id", "category_id"],
        columns="quarter",
        values="spend_rub",
        aggfunc="sum",
        fill_value=0
    )

    quarterly = quarterly.reindex(
        columns=[1, 2, 3, 4],
        fill_value=0
    )

    quarterly.columns = [
        "spend_q1_2024",
        "spend_q2_2024",
        "spend_q3_2024",
        "spend_q4_2024",
    ]

    features = features.merge(
        quarterly.reset_index(),
        on=["user_id", "category_id"],
        how="left",
        validate="one_to_one"
    )

    for q in range(1, 5):
        features[f"share_q{q}_2024"] = (
            features[f"spend_q{q}_2024"]
            / features["total_spend_2024"].replace(0, np.nan)
        ).fillna(0)

    return features


def calculate_budget(monthly_base, rules):
    monthly_turnover = float(
        monthly_base["monthly_base"].sum()
    )

    horizon = rules["evaluation_horizon_months"]
    budget_share = rules["budget_share_of_organic_spend"]

    quarterly_turnover = monthly_turnover * horizon
    quarterly_budget = quarterly_turnover * budget_share

    return pd.DataFrame([{
        "monthly_turnover": monthly_turnover,
        "quarterly_turnover": quarterly_turnover,
        "budget_share": budget_share,
        "quarterly_budget": quarterly_budget,
    }])


def build_user_features(users, cards):
    columns = [
        "user_id",
        "birth_year",
        "client_since_year",
    ]

    features = users[columns].copy()

    features["age_2024"] = (
        2024 - features["birth_year"]
    )

    features["client_tenure_2024"] = (
        2024 - features["client_since_year"]
    ).clip(lower=0)

    features = features.drop(
        columns=["birth_year", "client_since_year"]
    )

    cards = cards.copy()

    cards["open_ym"] = pd.to_datetime(
        cards["open_ym"],
        errors="coerce"
    )

    cards = cards.loc[
        cards["open_ym"] < pd.Timestamp("2025-01-01")
    ].copy()

    cards["is_credit"] = (
        cards["card_type"]
        .astype(str)
        .str.lower()
        .str.contains("credit")
        .astype(int)
    )

    cards["is_debit"] = (
        cards["card_type"]
        .astype(str)
        .str.lower()
        .str.contains("debit")
        .astype(int)
    )

    card_features = cards.groupby("user_id").agg(
        num_cards_2024=("card_index", "nunique"),
        num_credit_cards_2024=("is_credit", "sum"),
        num_debit_cards_2024=("is_debit", "sum"),
    ).reset_index()

    features = features.merge(
        card_features,
        on="user_id",
        how="left",
        validate="one_to_one"
    )

    card_columns = [
        "num_cards_2024",
        "num_credit_cards_2024",
        "num_debit_cards_2024",
    ]

    features[card_columns] = (
        features[card_columns].fillna(0).astype(int)
    )

    return features


def build_training_data(
    monthly_spend,
    category_features,
    user_features,
    categories,
    offers
):
    eligible_ids = categories.loc[
        categories["eligible"] == 1,
        "category_id"
    ]

    training = monthly_spend.loc[
        monthly_spend["month"].between(
            "2025-01", "2025-09"
        )
        & monthly_spend["category_id"].isin(eligible_ids),
        ["user_id", "category_id", "month", "spend_rub"]
    ].copy()

    training = training.rename(
        columns={"spend_rub": "target_spend"}
    )

    offer_keys = [
        "user_id",
        "category_id",
        "month"
    ]

    offers = offers[
        offer_keys + ["rate_pct"]
    ].copy()

    if offers.duplicated(offer_keys).any():
        raise ValueError("Найдены повторяющиеся предложения")

    training = training.merge(
        offers,
        on=offer_keys,
        how="left",
        validate="one_to_one"
    )

    training["rate_pct"] = (
        training["rate_pct"].fillna(0).astype(int)
    )

    training = training.merge(
        category_features,
        on=["user_id", "category_id"],
        how="left",
        validate="many_to_one"
    )

    training = training.merge(
        user_features,
        on="user_id",
        how="left",
        validate="many_to_one"
    )

    training["month_num"] = (
        training["month"].str[-2:].astype(int)
    )

    previous_year = monthly_spend.loc[
        monthly_spend["month"].str.startswith("2024"),
        ["user_id", "category_id", "month", "spend_rub"]
    ].copy()

    previous_year["month_num"] = (
        previous_year["month"].str[-2:].astype(int)
    )

    previous_year = previous_year.drop(
        columns="month"
    ).rename(
        columns={"spend_rub": "same_month_spend_2024"}
    )

    training = training.merge(
        previous_year,
        on=["user_id", "category_id", "month_num"],
        how="left",
        validate="many_to_one"
    )

    training["same_month_spend_2024"] = (
        training["same_month_spend_2024"].fillna(0)
    )

    return training
