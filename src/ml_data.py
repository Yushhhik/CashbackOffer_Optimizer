
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "data" / "processed"


def load_uplift(filename="uplift.parquet"):
    path = ML_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Не найден ML-файл: {path}"
        )

    df = pd.read_parquet(path)

    required_columns = {
        "user_id",
        "category_id",
        "rate_pct",
        "cate_pred",
        "pred_spend_without_offer",
        "m_c",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Отсутствуют колонки: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Файл ML-прогнозов пустой")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError(
            "В обязательных колонках есть пропуски"
        )

    keys = [
        "user_id",
        "category_id",
        "rate_pct"
    ]

    if df.duplicated(keys).any():
        raise ValueError(
            "Найдены повторяющиеся ML-прогнозы"
        )

    return df


def load_ml_file(filename):
    path = ML_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Не найден ML-файл: {path}"
        )

    return pd.read_parquet(path)
