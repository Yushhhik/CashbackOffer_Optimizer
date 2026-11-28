
from pathlib import Path
from dataclasses import dataclass
import json

import pandas as pd

from src.config import Config


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

REQUIRED_FILES = [
    "users.csv",
    "cards.csv",
    "transactions.csv",
    "categories.csv",
    "offers_log.csv",
    "mcc_catalog.csv",
    "offer_rules.json",
    "submission_template.csv",
]


@dataclass
class RawData:
    users: pd.DataFrame
    cards: pd.DataFrame
    transactions: pd.DataFrame
    categories: pd.DataFrame
    offers: pd.DataFrame | None = None


def check_data_files():
    missing_files = [
        filename
        for filename in REQUIRED_FILES
        if not (RAW_DATA_DIR / filename).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Отсутствуют файлы: {missing_files}"
        )

    print("Все исходные файлы найдены!")


def read_csv(path, sep=";"):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")

    return pd.read_csv(path, sep=sep, encoding="utf-8")


def load_users():
    return read_csv(RAW_DATA_DIR / "users.csv")


def load_cards():
    return read_csv(RAW_DATA_DIR / "cards.csv")


def load_categories():
    return read_csv(RAW_DATA_DIR / "categories.csv")


def load_offers():
    return read_csv(RAW_DATA_DIR / "offers_log.csv")


def load_mcc_catalog():
    return read_csv(RAW_DATA_DIR / "mcc_catalog.csv")


def load_rules():
    with open(
        RAW_DATA_DIR / "offer_rules.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def load_transactions(chunksize=None, nrows=None, usecols=None):
    return pd.read_csv(
        RAW_DATA_DIR / "transactions.csv",
        sep=";",
        encoding="utf-8",
        chunksize=chunksize,
        nrows=nrows,
        usecols=usecols,
        low_memory=False
    )


def load_data():
    check_data_files()

    return {
        "users": load_users(),
        "cards": load_cards(),
        "categories": load_categories(),
        "offers": load_offers(),
        "mcc_catalog": load_mcc_catalog(),
        "rules": load_rules(),
    }


def iter_transaction_chunks(chunksize=250_000):
    columns = [
        "user_id",
        "category_id",
        "ts",
        "amount_rub",
        "cashback_rub",
        "error",
    ]

    for chunk in load_transactions(
        chunksize=chunksize,
        usecols=columns
    ):
        chunk["month"] = chunk["ts"].str.slice(0, 7)
        chunk["year"] = chunk["ts"].str.slice(0, 4).astype(int)

        yield chunk


def clean_transactions(df):
    mask = (
        df["error"]
        .fillna("")
        .str.strip()
        .eq("")
    )

    return df.loc[mask].copy()


def load_raw(cfg: Config):
    sep = cfg.get("io.csv_sep", ";")

    users = read_csv(cfg.raw_path("users_file"), sep)
    cards = read_csv(cfg.raw_path("cards_file"), sep)
    categories = read_csv(cfg.raw_path("categories_file"), sep)

    transactions = pd.read_csv(
        cfg.raw_path("transactions_file"),
        sep=sep,
        low_memory=False
    )

    transactions = clean_transactions(transactions)

    transactions["ts"] = pd.to_datetime(
        transactions["ts"],
        errors="coerce"
    )

    transactions = transactions.dropna(
        subset=["user_id", "category_id", "ts", "amount_rub"]
    )

    transactions = transactions.loc[
        transactions["amount_rub"] > 0
    ].copy()

    offers_path = cfg.raw_path("offers_file")

    offers = (
        read_csv(offers_path, sep)
        if offers_path.exists()
        else None
    )

    return RawData(
        users=users,
        cards=cards,
        transactions=transactions,
        categories=categories,
        offers=offers
    )


def build_eligibility(raw):
    users = raw.users[["user_id", "segment"]].copy()

    if users["user_id"].duplicated().any():
        raise ValueError("Найдены повторяющиеся клиенты")

    users["segment"] = (
        users["segment"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return users.reset_index(drop=True)


def write_table(df, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / f"{name}.parquet"

    df.to_parquet(path, index=False)

    return path


def read_table(directory, name):
    directory = Path(directory)

    parquet = directory / f"{name}.parquet"
    csv = directory / f"{name}.csv"

    if parquet.exists():
        return pd.read_parquet(parquet)

    if csv.exists():
        return pd.read_csv(csv)

    raise FileNotFoundError(
        f"Не найдена таблица {name} в {directory}"
    )


if __name__ == "__main__":
    check_data_files()
