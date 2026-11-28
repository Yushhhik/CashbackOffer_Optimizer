
import numpy as np
import pandas as pd

from src.io_utils import (
    PROCESSED_DATA_DIR,
    load_categories,
    load_rules,
)

from src.uplift import (
    BaselineModel,
    SLearner,
    TLearner,
    ResidualLearner,
    XLearner,
    evaluate_model,
    build_prediction_data,
    predict_uplift,
)


def main():
    training = pd.read_parquet(
        PROCESSED_DATA_DIR / "training_data.parquet"
    )

    train = training.loc[
        training["month"].between(
            "2025-01", "2025-06"
        )
    ].copy()

    validation = training.loc[
        training["month"].between(
            "2025-07", "2025-09"
        )
    ].copy()

    categories = load_categories()
    rules = load_rules()

    models = {
        "Baseline": BaselineModel(),
        "S-Learner": SLearner(),
        "T-Learner": TLearner(),
        "Residual-Learner": ResidualLearner(),
        "X-Learner": XLearner(),
    }

    results = []

    for name, model in models.items():
        print(f"\nОбучение {name}...")

        model.fit(train)

        results.append(
            evaluate_model(
                model,
                validation,
                name
            )
        )

    metrics = pd.concat(
        results,
        ignore_index=True
    )

    metrics.to_parquet(
        PROCESSED_DATA_DIR / "model_comparison.parquet",
        index=False
    )

    print("\nСРАВНЕНИЕ ТРЁХ МОДЕЛЕЙ")

    print(
        metrics.round(2).to_string(index=False)
    )

    print("\nСРАВНЕНИЕ MAE")

    print(
        metrics.pivot(
            index="group",
            columns="model",
            values="mae"
        ).round(2).to_string()
    )

    print("\nСРАВНЕНИЕ RMSE")

    print(
        metrics.pivot(
            index="group",
            columns="model",
            values="rmse"
        ).round(2).to_string()
    )

    print("\nПроверочные прогнозы Uplift...")

    validation_data = validation.merge(
        categories[
            ["category_id", "r_max_pct"]
        ],
        on="category_id",
        how="left",
        validate="many_to_one"
    )

    validation_data["observed_rate"] = (
        validation_data["rate_pct"]
    )

    control = validation_data.copy()
    control["rate_pct"] = 0

    holdout_parts = []

    for name, model in models.items():
        control_predictions = model.predict(control)

        for rate in rules["rate_grid_pct"]:
            mask = (
                validation_data["r_max_pct"] >= rate
            ).to_numpy()

            scenario = validation_data.loc[mask].copy()
            scenario["rate_pct"] = rate

            treated_predictions = model.predict(
                scenario
            )

            part = scenario[
                [
                    "user_id",
                    "category_id",
                    "month",
                    "observed_rate",
                    "target_spend",
                    "same_month_spend_2024",
                    "active_months_2024",
                ]
            ].copy()

            part["model"] = name
            part["rate_pct"] = rate

            part["pred_spend_without_offer"] = (
                control_predictions[mask]
            )

            part["pred_spend_with_offer"] = (
                treated_predictions
            )

            part["cate_pred"] = (
                part["pred_spend_with_offer"]
                - part["pred_spend_without_offer"]
            )

            holdout_parts.append(part)

    holdout = pd.concat(
        holdout_parts,
        ignore_index=True
    )

    holdout.to_parquet(
        PROCESSED_DATA_DIR / "uplift_holdout.parquet",
        index=False
    )

    print(f"Проверочные прогнозы: {holdout.shape}")

    print("\nОбучение итогового T-Learner...")

    final_model = TLearner()
    final_model.fit(training)

    category_features = pd.read_parquet(
        PROCESSED_DATA_DIR / "client_category_features.parquet"
    )

    user_features = pd.read_parquet(
        PROCESSED_DATA_DIR / "user_features.parquet"
    )

    monthly_spend = pd.read_parquet(
        PROCESSED_DATA_DIR / "monthly_spend.parquet"
    )

    prediction_data = build_prediction_data(
        category_features,
        user_features,
        monthly_spend,
        categories,
        rules
    )

    uplift_t = predict_uplift(
        final_model,
        prediction_data
    )

    keys = [
        "user_id",
        "category_id",
        "rate_pct"
    ]

    assert not uplift_t.duplicated(keys).any()
    assert not uplift_t.isna().any().any()

    assert np.isfinite(
        uplift_t.select_dtypes(include="number")
        .to_numpy()
    ).all()

    uplift_t.to_parquet(
        PROCESSED_DATA_DIR / "uplift_tlearner.parquet",
        index=False
    )

    uplift_s = pd.read_parquet(
        PROCESSED_DATA_DIR / "uplift.parquet"
    )

    comparison = uplift_s.merge(
        uplift_t,
        on=keys,
        suffixes=("_s", "_t"),
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert comparison["_merge"].eq("both").all()

    comparison["difference"] = (
        comparison["cate_pred_t"]
        - comparison["cate_pred_s"]
    )

    comparison["same_sign"] = (
        np.sign(comparison["cate_pred_s"])
        == np.sign(comparison["cate_pred_t"])
    )

    print("\nСРАВНЕНИЕ ПРОГНОЗОВ UPLIFT")

    print(
        comparison.groupby("rate_pct")
        .agg(
            s_learner_mean=("cate_pred_s", "mean"),
            t_learner_mean=("cate_pred_t", "mean"),
            difference=("difference", "mean"),
            same_sign=("same_sign", "mean"),
        )
        .round(3)
        .to_string()
    )

    print("\nКорреляция прогнозов по ставкам:")

    for rate, group in comparison.groupby("rate_pct"):
        correlation = group["cate_pred_s"].corr(
            group["cate_pred_t"],
            method="spearman"
        )

        print(f"{rate}%: {correlation:.4f}")

    print("\nСтатистика T-Learner:")

    print(
        uplift_t["cate_pred"]
        .describe()
        .round(2)
    )

    print(
        "Положительный Uplift:",
        int(uplift_t["cate_pred"].gt(0).sum())
    )

    print(
        "Отрицательный Uplift:",
        int(uplift_t["cate_pred"].lt(0).sum())
    )

    print(
        "Нулевой Uplift:",
        int(uplift_t["cate_pred"].eq(0).sum())
    )

    print("\nОбучение итогового Residual Learner...")

    residual_model = ResidualLearner()
    residual_model.fit(training)

    uplift_residual = predict_uplift(
        residual_model,
        prediction_data
    )

    assert not uplift_residual.duplicated(keys).any()
    assert not uplift_residual.isna().any().any()
    assert len(uplift_residual) == len(uplift_s)

    assert np.isfinite(
        uplift_residual.select_dtypes(include="number")
        .to_numpy()
    ).all()

    uplift_residual.to_parquet(
        PROCESSED_DATA_DIR / "uplift_residual.parquet",
        index=False
    )

    print("\nСТАТИСТИКА RESIDUAL LEARNER")

    print(
        uplift_residual["cate_pred"]
        .describe()
        .round(2)
    )

    print("\nСредний Uplift по ставкам:")

    print(
        uplift_residual.groupby("rate_pct")["cate_pred"]
        .agg(["mean", "median", "min", "max"])
        .round(2)
    )

    print(
        "Положительный Uplift:",
        int(uplift_residual["cate_pred"].gt(0).sum())
    )

    print(
        "Отрицательный Uplift:",
        int(uplift_residual["cate_pred"].lt(0).sum())
    )


    print("\nОбучение итогового X-Learner...")

    x_model = XLearner()
    x_model.fit(training)

    uplift_x = predict_uplift(
        x_model,
        prediction_data
    )

    assert not uplift_x.duplicated(keys).any()
    assert not uplift_x.isna().any().any()
    assert len(uplift_x) == len(uplift_s)

    assert np.isfinite(
        uplift_x.select_dtypes(include="number")
        .to_numpy()
    ).all()

    assert (
        uplift_x["pred_spend_without_offer"]
        + uplift_x["cate_pred"] >= -1e-8
    ).all()

    uplift_x.to_parquet(
        PROCESSED_DATA_DIR / "uplift_xlearner.parquet",
        index=False
    )

    print("\nСТАТИСТИКА X-LEARNER")

    print(
        uplift_x["cate_pred"]
        .describe()
        .round(2)
    )

    print("\nСредний Uplift по ставкам:")

    print(
        uplift_x.groupby("rate_pct")["cate_pred"]
        .agg(["mean", "median", "min", "max"])
        .round(2)
    )

    print(
        "\nПоложительный Uplift:",
        int(uplift_x["cate_pred"].gt(0).sum())
    )

    print(
        "Отрицательный Uplift:",
        int(uplift_x["cate_pred"].lt(0).sum())
    )

    print(
        "Нулевой Uplift:",
        int(uplift_x["cate_pred"].eq(0).sum())
    )


    print("\nСравнение успешно завершено!")


if __name__ == "__main__":
    main()
