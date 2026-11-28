
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "artifacts" / "ml"


def load_uplift() -> pd.DataFrame:
    """Загружает ML-прогнозы для оптимизатора."""

    path = ML_DIR / "uplift.parquet"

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
            f"В uplift.parquet отсутствуют колонки: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("uplift.parquet пустой")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError(
            "В обязательных колонках uplift.parquet есть пропуски"
        )

    return df


def load_ml_file(filename: str) -> pd.DataFrame:
    """Загружает дополнительный ML-файл по имени."""

    path = ML_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")

    return pd.read_parquet(path)
