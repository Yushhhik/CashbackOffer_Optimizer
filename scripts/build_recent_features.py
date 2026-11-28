
import numpy as np
import pandas as pd

from src.io_utils import (
    PROCESSED_DATA_DIR,
    load_offers,
    load_categories,
    load_rules,
)

from src.recent_features import (
    RECENT_FEATURE_COLUMNS,
    build_recent_features,
    attach_recent_features,
)

from src.uplift import build_prediction_data


def main():
    monthly_spend = pd.read_parquet(
        PROCESSED_DATA_DIR / "monthly_spend.parquet"
    )

    category_features = pd.read_parquet(
        PROCESSED_DATA_DIR / "client_category_features.parquet"
    )

    user_features = pd.read_parquet(
        PROCESSED_DATA_DIR / "user_features.parquet"
    )

    training = pd.read_parquet(
        PROCESSED_DATA_DIR / "training_data.parquet"
    )

    offers = load_offers()
    categories = load_categories()
    rules = load_rules()

    snapshots = []

    for cutoff in [
        "2025-01",
        "2025-04",
        "2025-07",
        "2025-10"
    ]:
        print(f"\nРасчёт признаков на {cutoff}...")

        features = build_recent_features(
            monthly_spend,
            category_features,
            offers,
            cutoff
        )

        snapshots.append(features)

        print(f"Размер: {features.shape}")

    recent_features = pd.concat(
        snapshots,
        ignore_index=True
    )

    training_extended = attach_recent_features(
        training,
        recent_features
    )

    prediction_data = build_prediction_data(
        category_features,
        user_features,
        monthly_spend,
        categories,
        rules
    )

    prediction_extended = attach_recent_features(
        prediction_data,
        recent_features
    )

    for table in [
        recent_features,
        training_extended,
        prediction_extended
    ]:
        assert np.isfinite(
            table[RECENT_FEATURE_COLUMNS].to_numpy()
        ).all()

    recent_features.to_parquet(
        PROCESSED_DATA_DIR / "recent_features.parquet",
        index=False
    )

    training_extended.to_parquet(
        PROCESSED_DATA_DIR / "training_data_extended.parquet",
        index=False
    )

    prediction_extended.to_parquet(
        PROCESSED_DATA_DIR / "prediction_data_extended.parquet",
        index=False
    )

    print("\nРАЗМЕРЫ ТАБЛИЦ")

    print("recent_features:", recent_features.shape)
    print("training_extended:", training_extended.shape)
    print("prediction_extended:", prediction_extended.shape)

    print("\nСТАТИСТИКА НОВЫХ ПРИЗНАКОВ")

    print(
        recent_features[RECENT_FEATURE_COLUMNS]
        .describe()
        .round(2)
        .T
        .to_string()
    )

    print("\nСРЕДНИЕ ЗНАЧЕНИЯ ПО КВАРТАЛАМ")

    print(
        recent_features.groupby("snapshot_month")[
            [
                "spend_last_3m",
                "purchases_last_3m",
                "offers_last_3m",
                "months_since_purchase"
            ]
        ]
        .mean()
        .round(2)
        .to_string()
    )

    print("\nПРОВЕРКА ПРОПУСКОВ")

    print(
        training_extended[RECENT_FEATURE_COLUMNS]
        .isna()
        .sum()
        .to_string()
    )

    print("\nНовые признаки успешно созданы!")


if __name__ == "__main__":
    main()
