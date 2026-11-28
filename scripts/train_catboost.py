
import numpy as np
import pandas as pd

from src.io_utils import (
    PROCESSED_DATA_DIR,
    load_categories,
    load_rules,
)

from src.uplift import (
    SLearner,
    CatBoostSLearner,
    evaluate_model,
    predict_uplift,
)

from src.recent_features import RECENT_FEATURE_COLUMNS


def main():
    training = pd.read_parquet(
        PROCESSED_DATA_DIR / "training_data_extended.parquet"
    )

    prediction_data = pd.read_parquet(
        PROCESSED_DATA_DIR / "prediction_data_extended.parquet"
    )

    categories = load_categories()
    rules = load_rules()

    train = training.loc[
        training["month"].between("2025-01", "2025-06")
    ].copy()

    validation = training.loc[
        training["month"].between("2025-07", "2025-09")
    ].copy()

    print(f"Обучение: {len(train):,}")
    print(f"Проверка: {len(validation):,}")

    print("\nОбучение S-Learner V1...")

    model_v1 = SLearner()
    model_v1.fit(train)

    print("\nОбучение S-Learner V2...")

    model_v2 = CatBoostSLearner()
    model_v2.fit(train)

    metrics = pd.concat([
        evaluate_model(
            model_v1,
            validation,
            "S-Learner"
        ),
        evaluate_model(
            model_v2,
            validation,
            "CatBoost-SLearner"
        )
    ], ignore_index=True)

    metrics.to_parquet(
        PROCESSED_DATA_DIR / "catboost_model_metrics.parquet",
        index=False
    )

    print("\nСРАВНЕНИЕ МОДЕЛЕЙ")
    print(metrics.round(2).to_string(index=False))

    for metric in ["mae", "rmse"]:
        comparison = metrics.pivot(
            index="group",
            columns="model",
            values=metric
        )

        comparison["improvement_pct"] = (
            (
                comparison["S-Learner"]
                - comparison["CatBoost-SLearner"]
            )
            / comparison["S-Learner"]
            * 100
        )

        print(f"\nСРАВНЕНИЕ {metric.upper()}")
        print(comparison.round(2).to_string())

    importance = model_v2.feature_importance()

    importance["is_new_feature"] = (
        importance["feature"].isin(
            RECENT_FEATURE_COLUMNS
        )
    )

    importance["importance_pct"] = (
        importance["importance"]
        / importance["importance"].sum()
        * 100
    )

    importance.to_parquet(
        PROCESSED_DATA_DIR / "feature_importance_catboost.parquet",
        index=False
    )

    print("\nТОП-20 ПРИЗНАКОВ")

    print(
        importance[
            [
                "feature",
                "importance_pct",
                "is_new_feature"
            ]
        ]
        .head(20)
        .round(2)
        .to_string(index=False)
    )

    new_importance = importance.loc[
        importance["is_new_feature"],
        "importance_pct"
    ].sum()

    print(
        f"\nДоля важности новых признаков: "
        f"{new_importance:.2f}%"
    )

    print("\nПроверочные прогнозы Uplift V2...")

    validation_data = validation.merge(
        categories[["category_id", "r_max_pct"]],
        on="category_id",
        how="left",
        validate="many_to_one"
    )

    validation_data["observed_rate"] = (
        validation_data["rate_pct"]
    )

    control = validation_data.copy()
    control["rate_pct"] = 0

    validation_data["pred_spend_without_offer"] = (
        model_v2.predict(control)
    )

    holdout_parts = []

    for rate in rules["rate_grid_pct"]:
        scenario = validation_data.loc[
            validation_data["r_max_pct"] >= rate
        ].copy()

        scenario["rate_pct"] = rate
        scenario["model"] = "CatBoost-SLearner"

        scenario["pred_spend_with_offer"] = (
            model_v2.predict(scenario)
        )

        scenario["cate_pred"] = (
            scenario["pred_spend_with_offer"]
            - scenario["pred_spend_without_offer"]
        )

        columns = [
            "user_id",
            "category_id",
            "month",
            "observed_rate",
            "target_spend",
            "same_month_spend_2024",
            "active_months_2024",
            "model",
            "rate_pct",
            "pred_spend_without_offer",
            "pred_spend_with_offer",
            "cate_pred",
        ]

        holdout_parts.append(scenario[columns])

    holdout_v2 = pd.concat(
        holdout_parts,
        ignore_index=True
    )

    holdout_path = (
        PROCESSED_DATA_DIR / "uplift_holdout.parquet"
    )

    previous_holdout = pd.read_parquet(holdout_path)

    previous_holdout = previous_holdout.loc[
        previous_holdout["model"] != "CatBoost-SLearner"
    ]

    combined_holdout = pd.concat(
        [previous_holdout, holdout_v2],
        ignore_index=True
    )

    holdout_keys = [
        "model",
        "user_id",
        "category_id",
        "month",
        "rate_pct"
    ]

    assert not combined_holdout.duplicated(
        holdout_keys
    ).any()

    combined_holdout.to_parquet(
        holdout_path,
        index=False
    )

    print("Проверочные прогнозы:", combined_holdout.shape)

    print("\nОбучение итогового S-Learner V2...")

    final_model = CatBoostSLearner()
    final_model.fit(training)

    uplift_v2 = predict_uplift(
        final_model,
        prediction_data
    )

    keys = [
        "user_id",
        "category_id",
        "rate_pct"
    ]

    assert not uplift_v2.duplicated(keys).any()
    assert not uplift_v2.isna().any().any()

    assert np.isfinite(
        uplift_v2.select_dtypes(include="number")
        .to_numpy()
    ).all()

    assert (
        uplift_v2["pred_spend_without_offer"] >= 0
    ).all()

    assert (
        uplift_v2["pred_spend_without_offer"]
        + uplift_v2["cate_pred"] >= -1e-8
    ).all()

    uplift_v1 = pd.read_parquet(
        PROCESSED_DATA_DIR / "uplift.parquet"
    )

    comparison = uplift_v1.merge(
        uplift_v2,
        on=keys,
        how="outer",
        suffixes=("_v1", "_v2"),
        indicator=True,
        validate="one_to_one"
    )

    assert comparison["_merge"].eq("both").all()

    uplift_v2.to_parquet(
        PROCESSED_DATA_DIR / "uplift_catboost.parque",
        index=False
    )

    comparison["difference"] = (
        comparison["cate_pred_v2"]
        - comparison["cate_pred_v1"]
    )

    comparison["same_sign"] = (
        np.sign(comparison["cate_pred_v1"])
        == np.sign(comparison["cate_pred_v2"])
    )

    print("\nСРАВНЕНИЕ UPLIFT V1 И V2")

    print(
        comparison.groupby("rate_pct")
        .agg(
            v1_mean=("cate_pred_v1", "mean"),
            v2_mean=("cate_pred_v2", "mean"),
            difference=("difference", "mean"),
            same_sign=("same_sign", "mean")
        )
        .round(3)
        .to_string()
    )

    print("\nКОРРЕЛЯЦИЯ ПРОГНОЗОВ")

    for rate, group in comparison.groupby("rate_pct"):
        correlation = group["cate_pred_v1"].corr(
            group["cate_pred_v2"],
            method="spearman"
        )

        print(f"{rate}%: {correlation:.4f}")

    print("\nСТАТИСТИКА UPLIFT V2")

    print(
        uplift_v2["cate_pred"]
        .describe()
        .round(2)
    )

    print("\nСредний Uplift по ставкам:")

    print(
        uplift_v2.groupby("rate_pct")["cate_pred"]
        .agg(["mean", "median", "min", "max"])
        .round(2)
        .to_string()
    )

    print(
        "\nПоложительный Uplift:",
        int(uplift_v2["cate_pred"].gt(0).sum())
    )

    print(
        "Отрицательный Uplift:",
        int(uplift_v2["cate_pred"].lt(0).sum())
    )

    print(
        "Нулевой Uplift:",
        int(uplift_v2["cate_pred"].eq(0).sum())
    )

    print("\nОбучение S-Learner V2 успешно завершено!")


if __name__ == "__main__":
    main()
