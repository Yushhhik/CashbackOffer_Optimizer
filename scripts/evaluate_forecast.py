
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.io_utils import load_raw, build_eligibility
from src.features import monthly_spend, expected_spend


def main():
    print("Загрузка данных...")

    cfg = Config.from_file("config.yaml")
    raw = load_raw(cfg)

    # Период обучения и тестирования
    cutoff = pd.Period("2025-06", freq="M")

    target_months = [
        "2025-07",
        "2025-08",
        "2025-09",
    ]

    target_periods = pd.PeriodIndex(target_months, freq="M")

    # --------------------------------------------------
    # 1. Подготовка месячных расходов
    # --------------------------------------------------

    print("Расчёт месячных расходов...")

    # monthly_spend самостоятельно обрабатывает исходные
    # транзакции и возвращает amount и month.
    monthly_all = monthly_spend(raw.transactions.copy())

    monthly_all["month"] = pd.PeriodIndex(
        monthly_all["month"], freq="M"
    )

    print(f"Всего записей monthly_spend: {len(monthly_all):,}")

    # --------------------------------------------------
    # 2. Разделение на обучение и тест
    # --------------------------------------------------

    train_monthly = monthly_all[
        monthly_all["month"] <= cutoff
    ].copy()

    actual_monthly = monthly_all[
        monthly_all["month"].isin(target_periods)
    ].copy()

    if train_monthly.empty:
        raise ValueError("Нет данных для обучения до июня 2025")

    if actual_monthly.empty:
        raise ValueError(
            "Нет фактических расходов за июль-сентябрь 2025"
        )

    print(f"Записей для обучения: {len(train_monthly):,}")
    print(f"Записей для проверки: {len(actual_monthly):,}")

    # --------------------------------------------------
    # 3. Клиенты и доступные категории
    # --------------------------------------------------

    eligibility = build_eligibility(raw)

    eligible_users = eligibility["user_id"].unique()

    categories = raw.categories.copy()

    if "eligible" in categories.columns:
        categories = categories[
            pd.to_numeric(
                categories["eligible"], errors="coerce"
            ) == 1
        ]

    category_ids = categories["category_id"].unique()

    print(f"Клиентов: {len(eligible_users):,}")
    print(f"Категорий: {len(category_ids):,}")

    # --------------------------------------------------
    # 4. Построение квартального прогноза
    # --------------------------------------------------

    print("Построение прогноза...")

    forecast = expected_spend(
        monthly=train_monthly,
        users=raw.users,
        target_months=target_months,
        lookback_months=int(
            cfg.get("features.lookback_months", 6)
        ),
        decay=float(
            cfg.get("features.decay", 0.85)
        ),
        season_shrink=float(
            cfg.get("features.season_shrink", 0.5)
        ),
        min_expected_spend=0.0,
    )

    if "expected_quarter_spend" not in forecast.columns:
        raise ValueError(
            "В прогнозе отсутствует expected_quarter_spend. "
            f"Получены колонки: {forecast.columns.tolist()}"
        )

    forecast = forecast.rename(
        columns={
            "expected_quarter_spend": "predicted"
        }
    )

    # --------------------------------------------------
    # 5. Фактические расходы за квартал
    # --------------------------------------------------

    actual = (
        actual_monthly
        .groupby(
            ["user_id", "category_id"],
            as_index=False
        )["amount"]
        .sum()
        .rename(columns={"amount": "actual"})
    )

    # --------------------------------------------------
    # 6. Полная сетка клиент × категория
    # --------------------------------------------------

    grid = pd.MultiIndex.from_product(
        [eligible_users, category_ids],
        names=["user_id", "category_id"]
    ).to_frame(index=False)

    result = grid.merge(
        forecast[
            ["user_id", "category_id", "predicted"]
        ],
        on=["user_id", "category_id"],
        how="left"
    )

    result = result.merge(
        actual,
        on=["user_id", "category_id"],
        how="left"
    )

    result["predicted"] = result["predicted"].fillna(0.0)
    result["actual"] = result["actual"].fillna(0.0)

    # --------------------------------------------------
    # 7. Расчёт MAE, RMSE и WAPE
    # --------------------------------------------------

    error = result["predicted"] - result["actual"]

    mae = np.abs(error).mean()

    rmse = np.sqrt(np.square(error).mean())

    actual_total = result["actual"].sum()
    predicted_total = result["predicted"].sum()

    if actual_total > 0:
        wape = np.abs(error).sum() / actual_total * 100
    else:
        wape = np.nan

    # --------------------------------------------------
    # 8. Вывод результатов
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("          FORECAST QUALITY — BACKTEST")
    print("=" * 50)

    print("Обучение: до июня 2025 включительно")
    print("Проверка: июль — сентябрь 2025")

    print(f"\nКоличество наблюдений: {len(result):,}")
    print(f"Количество клиентов: {result['user_id'].nunique():,}")
    print(f"Количество категорий: {result['category_id'].nunique():,}")

    print("\nСуммарные расходы:")
    print(f"Факт:    {actual_total:,.2f} руб.")
    print(f"Прогноз: {predicted_total:,.2f} руб.")

    print("\nМетрики:")
    print(f"MAE:  {mae:,.2f} руб.")
    print(f"RMSE: {rmse:,.2f} руб.")
    print(f"WAPE: {wape:.2f}%")

    print("=" * 50)

    # --------------------------------------------------
    # 9. Сохранение результатов
    # --------------------------------------------------

    output_dir = Path(
        cfg.get("paths.output_dir", "output")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        output_dir / "forecast_backtest.csv",
        sep=";",
        index=False
    )

    metrics = pd.DataFrame([{
        "training_period": "до 2025-06",
        "test_period": "2025-07 — 2025-09",
        "observations": len(result),
        "clients": result["user_id"].nunique(),
        "categories": result["category_id"].nunique(),
        "actual_total": actual_total,
        "predicted_total": predicted_total,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape,
    }])

    metrics.to_csv(
        output_dir / "forecast_metrics.csv",
        sep=";",
        index=False
    )

    print("\nФайлы сохранены:")
    print("output/forecast_metrics.csv")
    print("output/forecast_backtest.csv")


if __name__ == "__main__":
    main()
