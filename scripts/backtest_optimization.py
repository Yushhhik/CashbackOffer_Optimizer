
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml_optimizer import optimize_ml
from src.io_utils import load_rules

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "output" / "backtest_pooled"
MIN_TREATED = 5
MIN_CONTROL = 10
CASHBACK_WEIGHT = 0.7
SAFETY_MARGIN = 0.02
MIN_ROWS = 300


def prepare_history(holdout, users):
    history = holdout[
        [
            "user_id",
            "category_id",
            "month",
            "observed_rate",
            "target_spend",
            "same_month_spend_2024",
            "active_months_2024",
        ]
    ].drop_duplicates()

    history = history.merge(
        users[["user_id", "segment"]],
        on="user_id",
        validate="many_to_one",
    )

    history["spend_change"] = (
        history["target_spend"]
        - history["same_month_spend_2024"]
    )

    history["activity_group"] = pd.cut(
        history["active_months_2024"],
        bins=[-1, 3, 8, 12],
        labels=False,
    )

    return history


def evaluate_policy(selected, history, categories):
    policy = selected[
        ["segment", "category_id", "rate_pct"]
    ].merge(
        history,
        on=["segment", "category_id"],
        how="left",
    )

    policy = policy.merge(
        categories[["category_id", "m_c"]],
        on="category_id",
        validate="many_to_one",
    )

    group_cols = [
        "segment",
        "category_id",
        "rate_pct",
        "activity_group",
    ]

    results = []

    for keys, group in policy.groupby(group_cols):
        segment, category, rate, activity = keys
        treated = group[
            group["observed_rate"] == rate
        ]

        control = group[
            group["observed_rate"] == 0
        ]

        n = len(group)

        supported = (
            len(treated) >= MIN_TREATED
            and len(control) >= MIN_CONTROL
        )

        result = {
            "segment": segment,
            "category_id": category,
            "rate_pct": rate,
            "period": "2025-Q3",
            "activity_group": activity,
            "population": n,
            "treated_count": len(treated),
            "control_count": len(control),
            "supported": supported,
            "observed_uplift": np.nan,
            "incremental_turnover": np.nan,
            "expected_margin": np.nan,
            "expected_cashback": np.nan,
            "expected_profit": np.nan,
            "expected_score": np.nan,
        }

        if supported:
            uplift = (
                treated["spend_change"].mean()
                - control["spend_change"].mean()
            )

            treated_spend = treated["target_spend"].mean()

            incremental = n * uplift

            margin = incremental * group["m_c"].iloc[0]

            cashback = n * treated_spend * rate / 100

            result.update(
                {
                    "observed_uplift": uplift,
                    "incremental_turnover": incremental,
                    "expected_margin": margin,
                    "expected_cashback": cashback,
                    "expected_profit": margin - cashback,
                    "expected_score": (
                        margin - CASHBACK_WEIGHT * cashback
                    ),
                }
            )

        results.append(result)

    return pd.DataFrame(results)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    holdout = pd.read_parquet(
        DATA / "uplift_holdout.parquet"
    )

    users = pd.read_parquet(
        DATA / "eligibility.parquet"
    )

    categories = pd.read_parquet(
        DATA / "categories.parquet"
    )

    base = pd.read_parquet(
        DATA / "monthly_base.parquet"
    )

    budget = float(
        pd.read_parquet(
            DATA / "budget.parquet"
        )["quarterly_budget"].iloc[0]
    )

    rules = load_rules()

    rates = rules["rate_grid_pct"]

    history = prepare_history(holdout, users)

    print("Исторические наблюдения:", len(history))
    print("Клиенты:", history["user_id"].nunique())
    print("Месяцы:", sorted(history["month"].unique()))
    print("Бюджет:", round(budget, 2))

    summaries = []
    all_details = []
    all_selected = []

    for model, model_data in holdout.groupby("model"):
        print(f"\n{'=' * 60}")
        print("BACKTEST:", model)
        print("=" * 60)

        uplift = model_data.groupby(
            ["user_id", "category_id", "rate_pct"],
            as_index=False,
        ).agg(
            cate_pred=("cate_pred", "mean"),
            pred_spend_without_offer=(
                "pred_spend_without_offer", "mean"
            ),
        )

        uplift = uplift.merge(
            categories[["category_id", "m_c"]],
            on="category_id",
            validate="many_to_one",
        )

        result = optimize_ml(
            uplift=uplift,
            base=base,
            users=users,
            categories=categories,
            budget=budget,
            rates=rates,
            max_categories=3,
            months=3,
            safety_margin=SAFETY_MARGIN,
            min_rows=MIN_ROWS,
            cashback_weight=CASHBACK_WEIGHT,
        )

        selected = result.segment_offers.copy()

        details = evaluate_policy(
            selected,
            history,
            categories,
        )

        supported = details[details["supported"]]

        population = details["population"].sum()
        covered = supported["population"].sum()

        coverage = (
            100 * covered / population
            if population > 0
            else 0
        )

        predicted_profit = selected[
            "expected_profit"
        ].sum()

        summary = {
            "model": model,
            "rows": selected["rows"].sum(),
            "budget_cost": selected["cost"].sum(),
            "budget_utilization_pct": (
                100 * selected["cost"].sum() / budget
            ),
            "predicted_score": selected["score"].sum(),
            "predicted_profit": predicted_profit,
            "historical_score_covered": supported[
                "expected_score"
            ].sum(min_count=1),
            "historical_profit_covered": supported[
                "expected_profit"
            ].sum(min_count=1),
            "historical_turnover_covered": supported[
                "incremental_turnover"
            ].sum(min_count=1),
            "historical_cashback_covered": supported[
                "expected_cashback"
            ].sum(min_count=1),
            "coverage_pct": coverage,
            "covered_observations": covered,
            "total_observations": population,
            "matched_treated": supported[
                "treated_count"
            ].sum(),
            "matched_control": supported[
                "control_count"
            ].sum(),
        }

        summaries.append(summary)

        selected.insert(0, "model", model)
        details.insert(0, "model", model)

        all_selected.append(selected)
        all_details.append(details)

        print(pd.Series(summary).to_string())

    comparison = pd.DataFrame(summaries)

    details = pd.concat(
        all_details,
        ignore_index=True,
    )

    selected = pd.concat(
        all_selected,
        ignore_index=True,
    )

    comparison.to_csv(
        OUTPUT / "backtest_comparison.csv",
        index=False,
    )

    comparison.to_parquet(
        OUTPUT / "backtest_comparison.parquet",
        index=False,
    )

    details.to_parquet(
        OUTPUT / "backtest_details.parquet",
        index=False,
    )

    selected.to_csv(
        OUTPUT / "backtest_selected_offers.csv",
        index=False,
    )

    print("\n1. ИТОГОВОЕ СРАВНЕНИЕ")

    print(
        comparison[
            [
                "model",
                "predicted_score",
                "predicted_profit",
                "historical_score_covered",
                "historical_profit_covered",
                "coverage_pct",
                "matched_treated",
            ]
        ].round(2).to_string(index=False)
    )

    print("\n2. ВЫБРАННЫЕ ПРЕДЛОЖЕНИЯ")

    print(
        selected[
            [
                "model",
                "segment",
                "category_id",
                "rate_pct",
                "expected_profit",
                "score",
            ]
        ].round(2).to_string(index=False)
    )

    print("\n3. ПОКРЫТИЕ ИСТОРИЧЕСКИМИ ДАННЫМИ")

    print(
        comparison[
            [
                "model",
                "coverage_pct",
                "covered_observations",
                "total_observations",
                "matched_treated",
                "matched_control",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nРезультаты сохранены:", OUTPUT)


if __name__ == "__main__":
    main()
