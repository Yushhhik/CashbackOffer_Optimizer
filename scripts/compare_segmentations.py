from pathlib import Path

import numpy as np
import pandas as pd

from src.ml_optimizer import optimize_ml
from src.optimizer import expand_segment_offers
from src.constraints import validate_constraints
from src.io_utils import load_rules

from scripts.backtest_optimization import (
    prepare_history,
    evaluate_policy,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SEGMENTS = DATA / "segments"
OUTPUT = ROOT / "output" / "segmentation_comparison"

MODELS = {
    "v2": {
        "holdout": "S-Learner-V2",
        "prediction": "uplift_v2.parquet",
    },
    "v3_c": {
        "holdout": "S-Learner-V3-C",
        "prediction": "uplift_v3_c.parquet",
    },
}

SAFETY_MARGIN = 0.02
CASHBACK_WEIGHT = 0.7
MIN_ROWS = 300


def prepare_q3_uplift(holdout, categories):
    uplift = holdout.groupby(
        ["user_id", "category_id", "rate_pct"],
        as_index=False,
    ).agg(
        cate_pred=("cate_pred", "mean"),
        pred_spend_without_offer=(
            "pred_spend_without_offer", "mean"
        ),
    )

    return uplift.merge(
        categories[["category_id", "m_c"]],
        on="category_id",
        validate="many_to_one",
    )


def get_experiments(comparison, model, period):
    experiments = [
        {
            "experiment": f"bank_{model}_{period}",
            "method": "bank",
            "path": DATA / "eligibility.parquet",
        }
    ]

    successful = comparison.loc[
        (comparison["status"] == "success")
        & (comparison["model"] == model)
        & (comparison["period"] == period)
    ]

    for row in successful.itertuples():
        experiments.append({
            "experiment": row.experiment,
            "method": row.method,
            "path": SEGMENTS / f"{row.experiment}.parquet",
        })

    return experiments


def run_experiment(
    experiment,
    model,
    period,
    uplift,
    bank_users,
    categories,
    base,
    budget,
    rates,
    holdout,
):
    name = experiment["experiment"]

    users = pd.read_parquet(
        experiment["path"]
    )[["user_id", "segment"]].copy()

    assert not users["user_id"].duplicated().any()
    assert not users["segment"].isna().any()
    assert set(users["user_id"]) == set(bank_users["user_id"])

    sizes = users["segment"].value_counts()

    print(f"\n{'=' * 60}")
    print("EXPERIMENT:", name)
    print("Segments:", sizes.to_dict())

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

    submission = expand_segment_offers(
        selected,
        users,
    )

    submission = submission[
        ["user_id", "category_id", "rate_pct"]
    ].sort_values(
        ["user_id", "category_id"]
    ).reset_index(drop=True)

    errors = validate_constraints(
        sub=submission,
        users=users,
        categories=categories,
        rates=rates,
        max_categories=3,
        min_rows=MIN_ROWS,
    )

    if errors:
        raise RuntimeError(str(errors))

    assert selected["cost"].sum() <= budget + 1e-6

    summary = {
        "experiment": name,
        "model": model,
        "period": period,
        "method": experiment["method"],
        "n_segments": users["segment"].nunique(),
        "min_segment_size": int(sizes.min()),
        "max_segment_size": int(sizes.max()),
        "selected_offers": len(selected),
        "submission_rows": len(submission),
        "covered_users": submission["user_id"].nunique(),
        "budget_cost": selected["cost"].sum(),
        "budget_utilization_pct": (
            100 * selected["cost"].sum() / budget
        ),
        "predicted_score": selected["score"].sum(),
        "predicted_profit": selected["expected_profit"].sum(),
        "predicted_turnover": selected["incremental_turnover"].sum(),
        "predicted_cashback": selected["expected_cashback"].sum(),
        "status": "success",
    }

    details = pd.DataFrame()

    if period == "q3":
        history = prepare_history(
            holdout,
            users,
        )

        details = evaluate_policy(
            selected,
            history,
            categories,
        )

        supported = details.loc[
            details["supported"]
        ]

        population = details["population"].sum()
        covered = supported["population"].sum()

        historical_score = supported[
            "expected_score"
        ].sum(min_count=1)

        historical_profit = supported[
            "expected_profit"
        ].sum(min_count=1)

        summary.update({
            "historical_score_covered": historical_score,
            "historical_profit_covered": historical_profit,
            "historical_turnover_covered": supported[
                "incremental_turnover"
            ].sum(min_count=1),
            "historical_cashback_covered": supported[
                "expected_cashback"
            ].sum(min_count=1),
            "coverage_pct": (
                100 * covered / population
                if population > 0 else 0
            ),
            "covered_observations": covered,
            "total_observations": population,
            "matched_treated": supported[
                "treated_count"
            ].sum(),
            "matched_control": supported[
                "control_count"
            ].sum(),
            "historical_score_per_observation": (
                historical_score / covered
                if covered > 0 else np.nan
            ),
            "historical_profit_per_observation": (
                historical_profit / covered
                if covered > 0 else np.nan
            ),
        })

        details.insert(0, "experiment", name)
        details.insert(1, "model", model)

    if period == "q4":
        submission.to_csv(
            OUTPUT / "submissions" / f"{name}.csv",
            sep=";",
            index=False,
        )

        users.to_parquet(
            OUTPUT / "assignments" / f"{name}.parquet",
            index=False,
        )

    selected.insert(0, "experiment", name)
    selected.insert(1, "model", model)
    selected.insert(2, "period", period)

    print(pd.Series(summary).to_string())

    return summary, selected, details


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    (OUTPUT / "submissions").mkdir(
        exist_ok=True
    )

    (OUTPUT / "assignments").mkdir(
        exist_ok=True
    )

    comparison = pd.read_parquet(
        DATA / "segmentation_comparison.parquet"
    )

    bank_users = pd.read_parquet(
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

    rates = load_rules()["rate_grid_pct"]

    holdout = pd.read_parquet(
        DATA / "uplift_holdout.parquet"
    )

    holdout = holdout.loc[
        holdout["model"].isin(
            [value["holdout"] for value in MODELS.values()]
        )
    ]

    summaries = []
    all_selected = []
    all_details = []

    for model, config in MODELS.items():
        model_holdout = holdout.loc[
            holdout["model"] == config["holdout"]
        ].copy()

        assert not model_holdout.empty

        q3_uplift = prepare_q3_uplift(
            model_holdout,
            categories,
        )

        q4_uplift = pd.read_parquet(
            DATA / config["prediction"]
        )

        for period, uplift in [
            ("q3", q3_uplift),
            ("q4", q4_uplift),
        ]:
            experiments = get_experiments(
                comparison,
                model,
                period,
            )

            for experiment in experiments:
                try:
                    summary, selected, details = run_experiment(
                        experiment=experiment,
                        model=model,
                        period=period,
                        uplift=uplift,
                        bank_users=bank_users,
                        categories=categories,
                        base=base,
                        budget=budget,
                        rates=rates,
                        holdout=model_holdout,
                    )

                except (ValueError, RuntimeError) as error:
                    print("FAILED:", error)

                    summaries.append({
                        "experiment": experiment["experiment"],
                        "model": model,
                        "period": period,
                        "method": experiment["method"],
                        "status": "failed",
                        "error": str(error),
                    })

                    continue

                summaries.append(summary)
                all_selected.append(selected)

                if not details.empty:
                    all_details.append(details)

    results = pd.DataFrame(summaries)

    successful = results.loc[
        results["status"] == "success"
    ].copy()

    q3 = successful.loc[
        successful["period"] == "q3"
    ].copy()

    q4 = successful.loc[
        successful["period"] == "q4"
    ].copy()

    q3 = q3.sort_values(
        "historical_score_covered",
        ascending=False,
    )

    q4 = q4.sort_values(
        "predicted_score",
        ascending=False,
    )

    for data in [q3, q4]:
        data["bank_predicted_score"] = data.groupby(
            "model"
        )["predicted_score"].transform(
            lambda values: values.loc[
                data.loc[values.index, "method"] == "bank"
            ].iloc[0]
        )

        data["score_gain_vs_bank"] = (
            data["predicted_score"]
            - data["bank_predicted_score"]
        )

    q3["bank_historical_score"] = q3.groupby(
        "model"
    )["historical_score_covered"].transform(
        lambda values: values.loc[
            q3.loc[values.index, "method"] == "bank"
        ].iloc[0]
    )

    q3["historical_score_gain_vs_bank"] = (
        q3["historical_score_covered"]
        - q3["bank_historical_score"]
    )

    q3["configuration"] = q3["experiment"].str.replace(
        "_q3", "", regex=False
    )

    q4["configuration"] = q4["experiment"].str.replace(
        "_q4", "", regex=False
    )

    combined = q3.merge(
        q4,
        on="configuration",
        suffixes=("_q3", "_q4"),
        validate="one_to_one",
    )

    results.to_csv(
        OUTPUT / "all_experiments.csv",
        index=False,
    )

    q3.to_csv(
        OUTPUT / "comparison_q3.csv",
        index=False,
    )

    q4.to_csv(
        OUTPUT / "comparison_q4.csv",
        index=False,
    )

    combined.to_csv(
        OUTPUT / "comparison_combined.csv",
        index=False,
    )

    if all_selected:
        pd.concat(
            all_selected,
            ignore_index=True,
        ).to_parquet(
            OUTPUT / "selected_offers.parquet",
            index=False,
        )

    if all_details:
        pd.concat(
            all_details,
            ignore_index=True,
        ).to_parquet(
            OUTPUT / "backtest_details.parquet",
            index=False,
        )

    print("\n1. Q3 HISTORICAL COMPARISON")

    print(q3[[
        "experiment",
        "n_segments",
        "predicted_score",
        "historical_score_covered",
        "historical_profit_covered",
        "coverage_pct",
        "matched_treated",
        "historical_score_per_observation",
    ]].round(2).to_string(index=False))

    print("\n2. Q4 PREDICTED COMPARISON")

    print(q4[[
        "experiment",
        "n_segments",
        "predicted_score",
        "predicted_profit",
        "budget_utilization_pct",
        "score_gain_vs_bank",
    ]].round(2).to_string(index=False))

    print("\n3. COMBINED COMPARISON")

    print(combined[[
        "configuration",
        "historical_score_covered_q3",
        "historical_profit_covered_q3",
        "coverage_pct_q3",
        "matched_treated_q3",
        "predicted_score_q4",
        "predicted_profit_q4",
        "budget_utilization_pct_q4",
    ]].round(2).to_string(index=False))

    print("\nTOTAL:", len(results))
    print("SUCCESSFUL:", len(successful))
    print("FAILED:", len(results) - len(successful))
    print("OUTPUT:", OUTPUT)


if __name__ == "__main__":
    main()