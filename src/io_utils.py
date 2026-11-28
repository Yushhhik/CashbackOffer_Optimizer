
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


if __name__ == "__main__":
    check_data_files()
