
import pandas as pd

from src.io_utils import (
    load_data,
    PROCESSED_DATA_DIR,
)

from src.features import (
    build_user_features,
    build_training_data,
)


def main():
    data = load_data()

    monthly_spend = pd.read_parquet(
        PROCESSED_DATA_DIR / "monthly_spend.parquet"
    )

    category_features = pd.read_parquet(
        PROCESSED_DATA_DIR / "client_category_features.parquet"
    )

    print("\nФормирование признаков клиентов...")

    user_features = build_user_features(
        data["users"],
        data["cards"]
    )

    print("\nФормирование обучающей выборки...")

    training = build_training_data(
        monthly_spend,
        category_features,
        user_features,
        data["categories"],
        data["offers"]
    )

    expected_rows = (
        data["users"]["user_id"].nunique()
        * data["categories"]["eligible"].eq(1).sum()
        * 9
    )

    assert len(training) == expected_rows

    assert not training.duplicated(
        ["user_id", "category_id", "month"]
    ).any()

    assert training["rate_pct"].isin(
        [0, 1, 2, 3, 5, 7, 10]
    ).all()

    assert training["target_spend"].notna().all()

    user_features.to_parquet(
        PROCESSED_DATA_DIR / "user_features.parquet",
        index=False
    )

    training.to_parquet(
        PROCESSED_DATA_DIR / "training_data.parquet",
        index=False
    )

    print("\nРазмеры таблиц:")

    print(
        f"user_features: {user_features.shape}"
    )

    print(
        f"training_data: {training.shape}"
    )

    print("\nРаспределение ставок кешбэка:")

    print(
        training["rate_pct"]
        .value_counts()
        .sort_index()
    )

    print("\nСредние расходы по ставкам:")

    print(
        training.groupby("rate_pct")
        ["target_spend"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    print("\nПропущенные значения:")

    missing = training.isna().sum()

    print(missing[missing > 0])

    print("\nСтолбцы обучающей выборки:")

    print(training.columns.tolist())

    print("\nПервые пять строк:")

    print(
        training[
            [
                "user_id",
                "category_id",
                "month",
                "rate_pct",
                "target_spend"
            ]
        ].head().to_string(index=False)
    )

    print("\nОбучающая выборка успешно создана!")


if __name__ == "__main__":
    main()
