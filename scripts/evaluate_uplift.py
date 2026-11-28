
import numpy as np
import pandas as pd

from src.io_utils import PROCESSED_DATA_DIR


def evaluate_group(data, rate):
    data = data.loc[
        data["observed_rate"].isin([0, rate])
    ].copy()

    data["treated"] = data["observed_rate"].eq(rate)

    data["spend_change"] = (
        data["target_spend"]
        - data["same_month_spend_2024"]
    )

    data["activity_group"] = pd.cut(
        data["active_months_2024"],
        bins=[-1, 3, 8, 12],
        labels=False
    )

    keys = [
        "category_id",
        "month",
        "activity_group"
    ]

    treated = (
        data.loc[data["treated"]]
        .groupby(keys)
        .agg(
            treated_count=("user_id", "size"),
            treated_change=("spend_change", "mean"),
            predicted_uplift=("cate_pred", "mean")
        )
        .reset_index()
    )

    control = (
        data.loc[~data["treated"]]
        .groupby(keys)
        .agg(
            control_count=("user_id", "size"),
            control_change=("spend_change", "mean")
        )
        .reset_index()
    )

    matched = treated.merge(
        control,
        on=keys,
        how="inner"
    )

    matched = matched.loc[
        matched["control_count"] >= 10
    ].copy()

    total_treated = int(data["treated"].sum())

    if matched.empty:
        return {
            "observed_uplift": np.nan,
            "predicted_uplift": np.nan,
            "bias": np.nan,
            "treated_count": 0,
            "coverage_pct": 0
        }

    matched["observed_uplift"] = (
        matched["treated_change"]
        - matched["control_change"]
    )

    weights = matched["treated_count"]

    observed = np.average(
        matched["observed_uplift"],
        weights=weights
    )

    predicted = np.average(
        matched["predicted_uplift"],
        weights=weights
    )

    return {
        "observed_uplift": observed,
        "predicted_uplift": predicted,
        "bias": predicted - observed,
        "treated_count": int(weights.sum()),
        "coverage_pct": (
            weights.sum() / total_treated * 100
            if total_treated else 0
        )
    }


def main():
    data = pd.read_parquet(
        PROCESSED_DATA_DIR / "uplift_holdout.parquet"
    )

    results = []

    for (model, rate), group in data.groupby(
        ["model", "rate_pct"]
    ):
        group = group.copy()

        group["rank"] = (
            group.groupby(
                ["category_id", "month"]
            )["cate_pred"]
            .rank(pct=True, method="average")
        )

        groups = {
            "all": group,
            "top_20": group.loc[group["rank"] > 0.8],
            "bottom_20": group.loc[group["rank"] <= 0.2]
        }

        for name, subset in groups.items():
            result = evaluate_group(subset, rate)

            result["model"] = model
            result["rate_pct"] = rate
            result["group"] = name

            results.append(result)

    results = pd.DataFrame(results)

    columns = [
        "model",
        "rate_pct",
        "group",
        "observed_uplift",
        "predicted_uplift",
        "bias",
        "treated_count",
        "coverage_pct"
    ]

    results = results[columns]

    print("\n1. СООТВЕТСТВИЕ ПРОГНОЗОВ ДАННЫМ")

    print(
        results.loc[results["group"] == "all"]
        .round(2)
        .to_string(index=False)
    )

    print("\n2. КАЧЕСТВО РАНЖИРОВАНИЯ")

    ranking = results.pivot(
        index=["model", "rate_pct"],
        columns="group",
        values="observed_uplift"
    ).reset_index()

    ranking["ranking_difference"] = (
        ranking["top_20"]
        - ranking["bottom_20"]
    )

    print(ranking.round(2).to_string(index=False))

    print("\n3. ПОДРОБНАЯ ПРОВЕРКА СТАВКИ 1%")

    print(
        results.loc[results["rate_pct"] == 1]
        .round(2)
        .to_string(index=False)
    )

    results.to_parquet(
        PROCESSED_DATA_DIR / "uplift_evaluation.parquet",
        index=False
    )

    ranking.to_parquet(
        PROCESSED_DATA_DIR / "uplift_ranking.parquet",
        index=False
    )

    print("\nОценка Uplift успешно завершена!")


if __name__ == "__main__":
    main()
