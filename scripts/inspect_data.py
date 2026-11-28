
import pandas as pd

from src.io_utils import (
    load_data,
    load_transactions,
    RAW_DATA_DIR,
)


def inspect_dataframe(name, df):
    print("\n" + "=" * 70)
    print(name.upper())
    print("=" * 70)

    print(f"Количество строк: {len(df):,}")
    print(f"Количество столбцов: {len(df.columns)}")
    print(f"Дубликаты: {df.duplicated().sum()}")

    print("\nСтолбцы и типы данных:")
    print(df.dtypes.to_string())

    print("\nПропущенные значения:")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("Пропусков нет")
    else:
        print(missing.to_string())

    print("\nПервые 3 строки:")
    print(df.head(3).to_string(index=False))


def inspect_transactions():
    file_path = RAW_DATA_DIR / "transactions.csv"

    print("\n" + "=" * 70)
    print("TRANSACTIONS")
    print("=" * 70)

    print(
        f"Размер файла: "
        f"{file_path.stat().st_size / 1024 ** 2:.2f} МБ"
    )

    sample = load_transactions(nrows=1000)

    inspect_dataframe("transactions_sample", sample)


def main():
    data = load_data()

    for name, df in data.items():
        if isinstance(df, pd.DataFrame):
            inspect_dataframe(name, df)

    inspect_transactions()

    print("\n" + "=" * 70)
    print("Диагностика завершена")


if __name__ == "__main__":
    main()
