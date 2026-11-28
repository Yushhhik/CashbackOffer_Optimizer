
import pandas as pd

from src.io_utils import load_transactions


def main():
    sample = load_transactions(nrows=5)

    print("Столбцы:")
    print(sample.columns.tolist())

    columns = [
        "user_id",
        "ts",
        "amount_rub",
        "category_id",
        "error",
    ]

    if "cashback_rub" in sample.columns:
        columns.append("cashback_rub")

    total_rows = 0
    positive_rows = 0
    negative_rows = 0
    zero_rows = 0
    invalid_amounts = 0
    invalid_dates = 0
    missing = pd.Series(dtype="int64")
    error_counts = pd.Series(dtype="int64")
    month_counts = pd.Series(dtype="int64")
    user_ids = set()
    category_ids = set()

    for i, chunk in enumerate(
        load_transactions(
            chunksize=250_000,
            usecols=columns
        ),
        start=1
    ):
        total_rows += len(chunk)

        missing = missing.add(
            chunk.isna().sum(),
            fill_value=0
        )

        amounts = pd.to_numeric(
            chunk["amount_rub"],
            errors="coerce"
        )

        dates = pd.to_datetime(
            chunk["ts"],
            format="%Y-%m-%d %H:%M",
            errors="coerce"
        )

        positive_rows += (amounts > 0).sum()
        negative_rows += (amounts < 0).sum()
        zero_rows += (amounts == 0).sum()
        invalid_amounts += amounts.isna().sum()
        invalid_dates += dates.isna().sum()

        errors = (
            chunk["error"]
            .astype("string")
            .fillna("<EMPTY>")
            .value_counts()
        )

        error_counts = error_counts.add(
            errors,
            fill_value=0
        )

        months = dates.dt.strftime("%Y-%m").value_counts()

        month_counts = month_counts.add(
            months,
            fill_value=0
        )

        user_ids.update(chunk["user_id"].dropna().unique())
        category_ids.update(
            chunk["category_id"].dropna().unique()
        )

        print(f"Обработано строк: {total_rows:,}")

    print("\n" + "=" * 60)
    print("ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 60)

    print(f"Всего операций: {total_rows:,}")
    print(f"Уникальных клиентов: {len(user_ids)}")
    print(f"Уникальных категорий: {len(category_ids)}")
    print(f"Положительных операций: {positive_rows:,}")
    print(f"Отрицательных операций: {negative_rows:,}")
    print(f"Нулевых операций: {zero_rows:,}")
    print(f"Некорректных сумм: {invalid_amounts:,}")
    print(f"Некорректных дат: {invalid_dates:,}")

    print("\nПропуски:")
    print(missing.astype(int).to_string())

    print("\nЗначения error:")
    print(error_counts.astype(int).to_string())

    print("\nКоличество операций по месяцам:")
    print(month_counts.sort_index().astype(int).to_string())


if __name__ == "__main__":
    main()
