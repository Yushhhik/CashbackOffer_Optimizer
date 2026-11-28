
import numpy as np
import pandas as pd

from src.io_utils import PROCESSED_DATA_DIR


def main():
    training = pd.read_parquet(
        PROCESSED_DATA_DIR / "training_data.parquet"
    )

    uplift = pd.read_parquet(
        PROCESSED_DATA_DIR / "uplift.parquet"
    )

    support = pd.read_parquet(
        PROCESSED_DATA_DIR / "treatment_support.parquet"
    )

    monthly_base = pd.read_parquet(
        PROCESSED_DATA_DIR / "monthly_base.parquet"
    )

    training["has_offer"] = training["rate_pct"] > 0

    print("\n1. СРАВНЕНИЕ ГРУПП ДО НАЧАЛА АКЦИЙ")

    columns = [
        "avg_monthly_spend_2024",
        "total_purchases_2024",
        "active_months_2024",
        "avg_purchase_rub_2024",
        "spend_volatility_2024",
        "age_2024",
        "num_cards_2024",
    ]

    balance = training.groupby("has_offer")[columns].mean().T

    balance.columns = [
        "without_offer",
        "with_offer"
    ]

    balance["difference_pct"] = (
        (
            balance["with_offer"]
            - balance["without_offer"]
        )
        / balance["without_offer"].replace(0, np.nan)
        * 100
    )

    print(balance.round(2).to_string())

    control = training.loc[
        ~training["has_offer"], columns
    ]

    treated = training.loc[
        training["has_offer"], columns
    ]

    pooled_std = np.sqrt(
        (control.var() + treated.var()) / 2
    )

    balance["smd"] = (
        (treated.mean() - control.mean())
        / pooled_std.replace(0, np.nan)
    )

    print("\nСтандартизированные различия групп:")

    print(
        balance["smd"]
        .sort_values(key=abs, ascending=False)
        .round(4)
    )

    print("\n2. ИСТОРИЧЕСКИЕ И ТЕКУЩИЕ РАСХОДЫ")

    training["spend_change"] = (
        training["target_spend"]
        - training["same_month_spend_2024"]
    )

    rate_stats = training.groupby("rate_pct").agg(
        rows=("user_id", "size"),
        historical_spend=("same_month_spend_2024", "mean"),
        actual_spend=("target_spend", "mean"),
        spend_change=("spend_change", "mean"),
    )

    print(rate_stats.round(2).to_string())

    print("\n3. КОЛИЧЕСТВО ПРИМЕРОВ ДЛЯ КАЖДОЙ СТАВКИ")

    print(
        support["training_rows"]
        .describe()
        .round(2)
    )

    print("\nКомбинации с количеством примеров меньше 30:")

    print(
        support.loc[
            support["training_rows"] < 30
        ].to_string(index=False)
    )

    print("\n4. ОТНОСИТЕЛЬНЫЙ UPLIFT")

    uplift["relative_uplift_pct"] = (
        uplift["cate_pred"]
        / uplift["pred_spend_without_offer"].replace(0, np.nan)
        * 100
    )

    print(
        uplift["relative_uplift_pct"]
        .describe(
            percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        )
        .round(2)
    )

    print("\nПрогнозы с ростом расходов более 100%:")

    print(
        int(
            (uplift["relative_uplift_pct"] > 100).sum()
        )
    )

    print("\nПрогнозы с нулевыми расходами без предложения:")

    print(
        int(
            uplift["pred_spend_without_offer"].eq(0).sum()
        )
    )

    print("\nОтносительный Uplift по ставкам:")

    print(
        uplift.groupby("rate_pct")["relative_uplift_pct"]
        .agg(["mean", "median"])
        .round(2)
    )

    print("\n5. МОНОТОННОСТЬ UPLIFT")

    ordered = uplift.sort_values(
        ["user_id", "category_id", "rate_pct"]
    ).copy()

    ordered["uplift_difference"] = (
        ordered.groupby(
            ["user_id", "category_id"]
        )["cate_pred"].diff()
    )

    comparisons = ordered["uplift_difference"].notna()

    violations = ordered["uplift_difference"] < -0.01

    print(
        "Всего сравнений:",
        int(comparisons.sum())
    )

    print(
        "Снижений Uplift при повышении ставки:",
        int(violations.sum())
    )

    print(
        "Доля снижений, %:",
        round(
            violations.sum() / comparisons.sum() * 100,
            2
        )
    )

    print("\n6. ЭКОНОМИЧЕСКАЯ ОЦЕНКА")

    uplift["pred_spend_with_offer"] = (
        uplift["pred_spend_without_offer"]
        + uplift["cate_pred"]
    )

    uplift["incremental_revenue"] = (
        uplift["cate_pred"] * uplift["m_c"]
    )

    uplift["expected_cashback"] = (
        uplift["pred_spend_with_offer"]
        * uplift["rate_pct"] / 100
    )

    uplift["expected_profit"] = (
        uplift["incremental_revenue"]
        - uplift["expected_cashback"]
    )

    uplift = uplift.merge(
        monthly_base,
        on=["user_id", "category_id"],
        how="left",
        validate="many_to_one"
    )

    assert uplift["monthly_base"].notna().all()

    uplift["quarterly_budget_cost"] = (
        uplift["monthly_base"]
        * uplift["rate_pct"] / 100
        * 3
    )

    uplift["profitable"] = uplift["expected_profit"] > 0

    profit_stats = uplift.groupby("rate_pct").agg(
        variants=("user_id", "size"),
        profitable_variants=("profitable", "sum"),
        profitable_share=("profitable", "mean"),
        avg_profit=("expected_profit", "mean"),
        max_profit=("expected_profit", "max"),
        avg_budget_cost=("quarterly_budget_cost", "mean"),
    )

    profit_stats["profitable_share"] *= 100

    print(profit_stats.round(2).to_string())

    print("\nВсего прибыльных вариантов:")

    print(int(uplift["profitable"].sum()))

    print("\nДоля прибыльных вариантов, %:")

    print(round(uplift["profitable"].mean() * 100, 2))

    print("\n10 наиболее прибыльных вариантов:")

    columns = [
        "user_id",
        "category_id",
        "rate_pct",
        "cate_pred",
        "pred_spend_without_offer",
        "expected_profit",
        "quarterly_budget_cost",
    ]

    print(
        uplift.nlargest(10, "expected_profit")[columns]
        .round(2)
        .to_string(index=False)
    )

    balance.to_parquet(
        PROCESSED_DATA_DIR / "treatment_balance.parquet"
    )

    rate_stats.to_parquet(
        PROCESSED_DATA_DIR / "historical_rate_stats.parquet"
    )

    profit_stats.to_parquet(
        PROCESSED_DATA_DIR / "profit_diagnostics.parquet"
    )

    print("\nДиагностика успешно завершена!")


if __name__ == "__main__":
    main()
