import numpy as np
import pandas as pd

from src.io_utils import (
    load_categories,
    load_rules,
    PROCESSED_DATA_DIR,
)

from src.uplift import (
    BaselineModel,
    SLearner,
    evaluate_model,
    build_prediction_data,
    predict_uplift,
)


def main():
    print("Загрузка подготовленных данных...")

    training = pd.read_parquet(
        PROCESSED_DATA_DIR / "training_data.parquet"
    )

    category_features = pd.read_parquet(
        PROCESSED_DATA_DIR / "client_category_features.parquet"
    )

    user_features = pd.read_parquet(
        PROCESSED_DATA_DIR / "user_features.parquet"
    )

    monthly_spend = pd.read_parquet(
        PROCESSED_DATA_DIR / "monthly_spend.parquet"
    )

    categories = load_categories()
    rules = load_rules()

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

    print(f"\nОбучение: {len(train):,} строк")
    print(f"Проверка: {len(validation):,} строк")

    print("\nОбучение Baseline...")

    baseline = BaselineModel()
    baseline.fit(train)

    baseline_metrics = evaluate_model(
        baseline,
        validation,
        "Baseline"
    )

    print("\nОбучение S-Learner...")

    s_learner = SLearner()
    s_learner.fit(train)

    s_learner_metrics = evaluate_model(
        s_learner,
        validation,
        "S-Learner"
    )

    metrics = pd.concat(
        [baseline_metrics, s_learner_metrics],
        ignore_index=True
    )

    print("\nСРАВНЕНИЕ МОДЕЛЕЙ")

    print(
        metrics.round(2).to_string(index=False)
    )

    metrics.to_parquet(
        PROCESSED_DATA_DIR / "model_metrics.parquet",
        index=False
    )

    print("\nОбучение итоговой модели...")

    final_model = SLearner()
    final_model.fit(training)

    importance = final_model.feature_importance()

    importance.to_parquet(
        PROCESSED_DATA_DIR / "feature_importance.parquet",
        index=False
    )

    print("\n10 наиболее важных признаков:")

    print(
        importance.head(10).to_string(index=False)
    )

    print("\nПодготовка данных на октябрь-декабрь...")

    prediction_data = build_prediction_data(
        category_features,
        user_features,
        monthly_spend,
        categories,
        rules
    )

    print(
        f"Строк для прогнозирования: "
        f"{len(prediction_data):,}"
    )

    support = (
        training.groupby(["category_id", "rate_pct"])
        .size()
        .rename("training_rows")
        .reset_index()
    )

    support = prediction_data[
        ["category_id", "rate_pct"]
    ].drop_duplicates().merge(
        support,
        on=["category_id", "rate_pct"],
        how="left"
    )

    support["training_rows"] = (
        support["training_rows"].fillna(0).astype(int)
    )

    support.to_parquet(
        PROCESSED_DATA_DIR / "treatment_support.parquet",
        index=False
    )

    print("\nСтавки и категории без примеров в обучении:")

    print(
        support.loc[
            support["training_rows"] == 0
        ].to_string(index=False)
    )

    print("\nРасчёт Uplift...")

    uplift = predict_uplift(
        final_model,
        prediction_data
    )

    assert not uplift.duplicated(
        ["user_id", "category_id", "rate_pct"]
    ).any()

    assert not uplift.isna().any().any()

    assert np.isfinite(
        uplift.select_dtypes(include="number")
        .to_numpy()
    ).all()

    assert (
        uplift["pred_spend_without_offer"] >= 0
    ).all()

    assert (
        uplift["pred_spend_without_offer"]
        + uplift["cate_pred"] >= -1e-8
    ).all()

    assert uplift["rate_pct"].isin(
        rules["rate_grid_pct"]
    ).all()

    assert len(uplift) == (
        prediction_data[
            ["user_id", "category_id", "rate_pct"]
        ].drop_duplicates().shape[0]
    )

    uplift.to_parquet(
        PROCESSED_DATA_DIR / "uplift.parquet",
        index=False
    )

    print("\nИТОГОВЫЙ ФАЙЛ")

    print(f"Размер: {uplift.shape}")

    print("\nПервые 10 строк:")

    print(
        uplift.head(10).round(4).to_string(index=False)
    )

    print("\nСтатистика Uplift:")

    print(
        uplift["cate_pred"].describe().round(2)
    )

    print("\nСредний Uplift по ставкам:")

    print(
        uplift.groupby("rate_pct")["cate_pred"]
        .agg(["count", "mean", "median", "min", "max"])
        .round(2)
    )

    print(
        "\nПоложительный Uplift:",
        int((uplift["cate_pred"] > 0).sum())
    )

    print(
        "Отрицательный Uplift:",
        int((uplift["cate_pred"] < 0).sum())
    )

    print(
        "Нулевой Uplift:",
        int((uplift["cate_pred"] == 0).sum())
    )

    print("\nФайл uplift.parquet успешно создан!")


if __name__ == "__main__":
    main()
