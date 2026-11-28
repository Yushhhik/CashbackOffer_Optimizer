
import numpy as np
import pandas as pd


def signed_log(values):
    return np.sign(values) * np.log1p(
        np.abs(values)
    )


def build_behavioral_segmentation_features(
    category_features,
    behavioral_features,
    user_features,
):
    data = category_features.merge(
        behavioral_features,
        on=["user_id", "category_id"],
        how="left",
        validate="one_to_one",
    )

    result = data.groupby("user_id").agg(
        annual_spend=("total_spend_2024", "sum"),
        annual_purchases=("total_purchases_2024", "sum"),
        annual_refunds=("total_refunds_2024", "sum"),
        mean_active_months=("active_months_2024", "mean"),
        mean_volatility=("spend_volatility_2024", "mean"),
        active_categories=("user_active_categories_2024", "first"),
        avg_ticket=("user_avg_ticket_2024", "first"),
    )

    data["online_purchases"] = (
        data["online_share_2024"]
        * data["total_purchases_2024"]
    )

    data["weekend_purchases"] = (
        data["weekend_share_2024"]
        * data["total_purchases_2024"]
    )

    data["night_purchases"] = (
        data["night_share_2024"]
        * data["total_purchases_2024"]
    )

    for name in ["online", "weekend", "night"]:
        counts = data.groupby("user_id")[
            f"{name}_purchases"
        ].sum()

        result[f"{name}_share"] = (
            counts
            / result["annual_purchases"].replace(0, np.nan)
        ).fillna(0)

    result["refund_ratio"] = (
        result["annual_refunds"]
        / result["annual_spend"].replace(0, np.nan)
    ).fillna(0)

    shares = data.pivot(
        index="user_id",
        columns="category_id",
        values="category_share_2024",
    ).fillna(0)

    shares.columns = [
        f"category_share_{category}"
        for category in shares.columns
    ]

    result = result.join(shares)

    result = result.reset_index().merge(
        user_features,
        on="user_id",
        how="left",
        validate="one_to_one",
    )

    log_columns = [
        "annual_spend",
        "annual_purchases",
        "annual_refunds",
        "avg_ticket",
        "mean_volatility",
    ]

    for column in log_columns:
        result[column] = signed_log(result[column])

    result = result.fillna(0)

    return result


def build_uplift_segmentation_features(
    uplift,
    monthly_base,
    cashback_weight=0.7,
):
    data = uplift.merge(
        monthly_base,
        on=["user_id", "category_id"],
        how="left",
        validate="many_to_one",
    )

    data["monthly_base"] = (
        data["monthly_base"].fillna(0)
    )

    data["pred_spend_with_offer"] = (
        data["pred_spend_without_offer"]
        + data["cate_pred"]
    ).clip(lower=0)

    data["expected_cashback"] = (
        data["pred_spend_with_offer"]
        * data["rate_pct"]
        / 100
    )

    data["budget_cost"] = (
        data["monthly_base"]
        * data["rate_pct"]
        / 100
    )

    data["expected_profit"] = (
        data["cate_pred"] * data["m_c"]
        - data["expected_cashback"]
    )

    data["expected_score"] = (
        data["cate_pred"] * data["m_c"]
        - cashback_weight * data["expected_cashback"]
    )

    data["positive_score"] = (
        data["expected_score"] > 0
    ).astype(int)

    result = data.groupby("user_id").agg(
        mean_uplift=("cate_pred", "mean"),
        max_uplift=("cate_pred", "max"),
        mean_control_spend=("pred_spend_without_offer", "mean"),
        mean_score=("expected_score", "mean"),
        max_score=("expected_score", "max"),
        max_profit=("expected_profit", "max"),
        positive_score_share=("positive_score", "mean"),
    )

    best = data.sort_values(
        ["user_id", "category_id", "expected_score"],
        ascending=[True, True, False],
    ).drop_duplicates(
        ["user_id", "category_id"]
    )

    columns = [
        "expected_score",
        "expected_profit",
        "cate_pred",
        "rate_pct",
    ]

    for column in columns:
        wide = best.pivot(
            index="user_id",
            columns="category_id",
            values=column,
        ).fillna(0)

        wide.columns = [
            f"{column}_category_{category}"
            for category in wide.columns
        ]

        result = result.join(wide)

    top_offers = best.sort_values(
        ["user_id", "expected_score"],
        ascending=[True, False],
    ).groupby("user_id").head(3)

    top_summary = top_offers.groupby("user_id").agg(
        top3_score=("expected_score", "sum"),
        top3_profit=("expected_profit", "sum"),
        top3_uplift=("cate_pred", "sum"),
        top3_budget=("budget_cost", "sum"),
    )

    result = result.join(top_summary)

    for column in result.columns:
        if (
            not column.startswith("rate_pct_")
            and column != "positive_score_share"
        ):
            result[column] = signed_log(
                result[column]
            )

    return result.reset_index().fillna(0)
