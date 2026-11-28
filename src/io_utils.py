
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import Config

log = logging.getLogger(__name__)


@dataclass
class RawData:
    users: pd.DataFrame
    cards: pd.DataFrame
    transactions: pd.DataFrame
    categories: pd.DataFrame
    offers: pd.DataFrame | None = None


def read_csv(path: Path, sep: str = ";") -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")
    return pd.read_csv(path, sep=sep)


def load_raw(cfg: Config) -> RawData:
    sep = cfg.get("io.csv_sep", ";")

    users = read_csv(cfg.raw_path("users_file"), sep)
    cards = read_csv(cfg.raw_path("cards_file"), sep)
    tx = read_csv(cfg.raw_path("transactions_file"), sep)
    categories = read_csv(cfg.raw_path("categories_file"), sep)

    offers_path = cfg.raw_path("offers_file")
    offers = read_csv(offers_path, sep) if offers_path.exists() else None

    required = {
        "users": (users, ["user_id", "segment"]),
        "cards": (cards, ["user_id"]),
        "transactions": (
            tx,
            ["user_id", "ts", "amount_rub", "category_id", "error"],
        ),
        "categories": (
            categories,
            ["category_id", "eligible", "m_c", "r_max_pct"],
        ),
    }

    for name, (df, columns) in required.items():
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(
                f"{name}: отсутствуют колонки {missing}. "
                f"Доступны: {list(df.columns)}"
            )

    tx = clean_transactions(tx)

    categories["eligible"] = pd.to_numeric(
        categories["eligible"], errors="coerce"
    ).fillna(0).astype(int)

    categories["r_max_pct"] = pd.to_numeric(
        categories["r_max_pct"], errors="coerce"
    )

    categories["m_c"] = pd.to_numeric(
        categories["m_c"], errors="coerce"
    )

    categories = categories[
        (categories["eligible"] == 1)
        & categories["r_max_pct"].notna()
        & categories["m_c"].notna()
    ].copy()

    categories["category_id"] = categories["category_id"].astype(int)

    log.info(
        "Загружено: users=%d, cards=%d, transactions=%d, eligible categories=%d",
        len(users), len(cards), len(tx), len(categories)
    )

    return RawData(
        users=users,
        cards=cards,
        transactions=tx,
        categories=categories,
        offers=offers,
    )


def clean_transactions(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.copy()

    tx["ts"] = pd.to_datetime(tx["ts"], errors="coerce")
    tx["amount_rub"] = pd.to_numeric(
        tx["amount_rub"], errors="coerce"
    )
    tx["cashback_rub"] = pd.to_numeric(
        tx["cashback_rub"], errors="coerce"
    ).fillna(0.0)

    tx["category_id"] = pd.to_numeric(
        tx["category_id"], errors="coerce"
    )

    tx = tx.dropna(
        subset=["user_id", "ts", "amount_rub", "category_id"]
    )

    # Ошибочные операции исключаются.
    tx = tx[tx["error"].isna()].copy()

    # Возвраты не считаются органическими покупками.
    tx = tx[tx["amount_rub"] > 0].copy()

    tx["category_id"] = tx["category_id"].astype(int)
    tx["month"] = tx["ts"].dt.to_period("M")
    tx = tx.sort_values(["user_id", "ts"])

    return tx.reset_index(drop=True)


def build_eligibility(raw: RawData) -> pd.DataFrame:
    """
    Eligibility клиента определяется наличием клиента в users.csv.
    Допустимые категории и r_max_pct хранятся отдельно в categories.csv.
    """

    users = raw.users[["user_id", "segment"]].drop_duplicates("user_id")

    users = users.dropna(subset=["segment"]).copy()

    users["segment"] = users["segment"].astype(str).str.strip().str.lower()

    return users.reset_index(drop=True)


def write_table(
    df: pd.DataFrame,
    directory: Path,
    name: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / f"{name}.parquet"

    try:
        df.to_parquet(path, index=False)
        return path
    except ImportError:
        path = directory / f"{name}.csv"
        df.to_csv(path, index=False)
        return path


def read_table(directory: Path, name: str) -> pd.DataFrame:
    parquet = directory / f"{name}.parquet"
    csv = directory / f"{name}.csv"

    if parquet.exists():
        return pd.read_parquet(parquet)

    if csv.exists():
        return pd.read_csv(csv)

    raise FileNotFoundError(
        f"Не найдена таблица {name} в {directory}. "
        "Сначала запустите scripts/build_features.py"
    )
