from pathlib import Path
import json

import pandas as pd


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


def load_users():
    return pd.read_csv(
        RAW_DATA_DIR / "users.csv",
        sep=";",
        encoding="utf-8"
    )


def load_cards():
    return pd.read_csv(
        RAW_DATA_DIR / "cards.csv",
        sep=";",
        encoding="utf-8"
    )


def load_categories():
    return pd.read_csv(
        RAW_DATA_DIR / "categories.csv",
        sep=";",
        encoding="utf-8"
    )


def load_offers():
    return pd.read_csv(
        RAW_DATA_DIR / "offers_log.csv",
        sep=";",
        encoding="utf-8"
    )


def load_mcc_catalog():
    return pd.read_csv(
        RAW_DATA_DIR / "mcc_catalog.csv",
        sep=";",
        encoding="utf-8"
    )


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


if __name__ == "__main__":
    check_data_files()
