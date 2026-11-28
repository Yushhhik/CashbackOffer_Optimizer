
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

from scripts.compare_segmentations import (
    prepare_q3_uplift,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SEGMENTS = DATA / "segments"
OUTPUT = ROOT / "output" / "pareto"

WEIGHTS = [
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.00,
]

CANDIDATES = {
    "bank": {
        "q3": DATA / "eligibility.parquet",
        "q4": DATA / "eligibility.parquet",
    },
    "full_k5": {
        "q3": None,
        "q4": SEGMENTS / "uplift_full_v2_q4_k5.parquet",
    },
    "score_k8": {
        "q3": SEGMENTS / "uplift_score_v2_q3_k8.parquet",
        "q4": SEGMENTS / "uplift_score_v2_q4_k8.parquet",
    },
    "score_k10": {
        "q3": SEGMENTS / "uplift_score_v2_q3_k10.parquet",
        "q4": SEGMENTS / "uplift_score_v2_q4_k10.parquet",
    },
}


def mark_pareto(data):
    data = data.copy()

    values = data[
        ["predicted_score", "predicted_profit"]
    ].to_numpy()

    flags = []

    for i, current in enumerate(values):
        dominates = (
            np.all(values >= current, axis=1)
            & np.any(values > current, axis=1)
        )

        flags.append(not dominates.any())

    data["pareto_efficient"] = flags

    return data


def run_experiment(
    candidate,
    period,
    weight,
    uplift,
    users,
    categories,
    base,
    budget,
    rates,
    history,
):
    name = (
        f"{candidate}_{period}_"
        f"w{round(weight * 100):03d}"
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
        safety_margin=0.02,
        min_rows=300,
        cashback_weight=weight,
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
        min_rows=300,
    )

    if errors:
        raise RuntimeError(str(errors))

    profit = selected["expected_profit"].sum()

    cashback = selected["expected_cashback"].sum()

    score = profit + 0.3 * cashback

    cost = selected["cost"].sum()

    assert cost <= budget + 1e-6

    summary = {
        "experiment": name,
        "candidate": candidate,
        "period": period,
        "cashback_weight": weight,
        "n_segments": users["segment"].nunique(),
        "selected_offers": len(selected),
        "submission_rows": len(submission),
        "covered_users": submission["user_id"].nunique(),
        "budget_cost": cost,
        "budget_utilization_pct": 100 * cost / budget,
        "predicted_score": score,
        "predicted_profit": profit,
        "predicted_cashback": cashback,
        "predicted_turnover": selected[
            "incremental_turnover"
        ].sum(),
        "status": "success",
    }

    selected["optimization_score"] = selected["score"]

    selected["score"] = (
        selected["expected_profit"]
        + 0.3 * selected["expected_cashback"]
    )

    details = pd.DataFrame()

    if period == "q3":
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

        historical_profit = supported[
            "expected_profit"
        ].sum(min_count=1)

        historical_cashback = supported[
            "expected_cashback"
        ].sum(min_count=1)

        historical_score = (
            historical_profit
            + 0.3 * historical_cashback
        )

        summary.update({
            "historical_score_covered": historical_score,
            "historical_profit_covered": historical_profit,
            "coverage_pct": (
                100 * covered / population
                if population > 0 else 0
            ),
            "covered_observations": covered,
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
        })

        details.insert(0, "experiment", name)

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

    selected.insert(1, "candidate", candidate)

    selected.insert(2, "period", period)

    selected.insert(3, "cashback_weight", weight)

    print(
        name,
        "| Score:", round(score, 2),
        "| Profit:", round(profit, 2),
        "| Budget:", round(100 * cost / budget, 2),
        "| Rows:", len(submission),
    )

    return summary, selected, details


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    (OUTPUT / "submissions").mkdir(exist_ok=True)

    (OUTPUT / "assignments").mkdir(exist_ok=True)

    categories = pd.read_parquet(
        DATA / "categories.parquet"
    )

    base = pd.read_parquet(
        DATA / "monthly_base.parquet"
    )

    bank_users = pd.read_parquet(
        DATA / "eligibility.parquet"
    )

    budget = float(
        pd.read_parquet(
            DATA / "budget.parquet"
        )["quarterly_budget"].iloc[0]
    )

    rates = load_rules()["rate_grid_pct"]

    holdout = pd.read_parquet(
        DATA / "uplift_holdout.parquet",
        filters=[
            ("model", "==", "S-Learner-V2")
        ],
    )

    q3_uplift = prepare_q3_uplift(
        holdout,
        categories,
    )

    q4_uplift = pd.read_parquet(
        DATA / "uplift_v2.parquet"
    )

    summaries = []
    all_selected = []
    all_details = []

    for candidate, paths in CANDIDATES.items():
        for period, uplift in [
            ("q3", q3_uplift),
            ("q4", q4_uplift),
        ]:
            path = paths[period]

            if path is None:
                continue

            users = pd.read_parquet(
                path
            )[["user_id", "segment"]]

            assert users["user_id"].is_unique

            assert not users["segment"].isna().any()

            assert set(users["user_id"]) == set(
                bank_users["user_id"]
            )

            history = None

            if period == "q3":
                history = prepare_history(
                    holdout,
                    users,
                )

            for weight in WEIGHTS:
                try:
                    summary, selected, details = run_experiment(
                        candidate=candidate,
                        period=period,
                        weight=weight,
                        uplift=uplift,
                        users=users,
                        categories=categories,
                        base=base,
                        budget=budget,
                        rates=rates,
                        history=history,
                    )

                except (ValueError, RuntimeError) as error:
                    print("FAILED:", candidate, period, weight, error)

                    summaries.append({
                        "candidate": candidate,
                        "period": period,
                        "cashback_weight": weight,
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

    q4 = mark_pareto(q4)

    q4 = q4.sort_values(
        "predicted_score",
        ascending=False,
    )

    historical_columns = [
        "historical_score_covered",
        "historical_profit_covered",
        "coverage_pct",
        "matched_treated",
        "historical_score_per_observation",
    ]

    combined = q4.drop(
        columns=historical_columns,
        errors="ignore",
    ).merge(
        q3[
            ["candidate", "cashback_weight"]
            + historical_columns
            ],
        on=["candidate", "cashback_weight"],
        how="left",
        validate="one_to_one",
    )

    frontier = combined.loc[
        combined["pareto_efficient"]
    ].copy()

    profitable = combined.loc[
        combined["predicted_profit"] >= 0
    ].copy()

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

    frontier.to_csv(
        OUTPUT / "pareto_frontier.csv",
        index=False,
    )

    profitable.to_csv(
        OUTPUT / "profitable_solutions.csv",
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

    columns = [
        "experiment",
        "cashback_weight",
        "predicted_score",
        "predicted_profit",
        "budget_utilization_pct",
        "historical_score_covered",
        "historical_profit_covered",
        "coverage_pct",
        "matched_treated",
    ]

    print("\n1. PARETO FRONTIER")

    print(
        frontier[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\n2. TOP PROFITABLE SOLUTIONS")

    print(
        profitable[columns]
        .head(15)
        .round(2)
        .to_string(index=False)
    )

    print("\n3. BANK SEGMENTATION")

    print(
        combined.loc[
            combined["candidate"] == "bank",
            columns,
        ]
        .round(2)
        .to_string(index=False)
    )

    print("\nTOTAL:", len(results))
    print("SUCCESSFUL:", len(successful))
    print("FAILED:", len(results) - len(successful))
    print("PARETO SOLUTIONS:", len(frontier))
    print("PROFITABLE SOLUTIONS:", len(profitable))
    print("OUTPUT:", OUTPUT)


if __name__ == "__main__":
    main()
