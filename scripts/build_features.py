
import pandas as pd

from src.io_utils import (
    load_data,
    PROCESSED_DATA_DIR,
)

from src.features import (
    aggregate_transactions,
    complete_monthly_base,
    complete_monthly_spend,
    build_category_features,
    calculate_budget,
)


def main():
    data = load_data()

    users = data["users"]
    categories = data["categories"]
    rules = data["rules"]

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nАгрегация транзакций...")

    monthly_base, monthly_spend = aggregate_transactions(
        categories
    )

    print("\nФормирование полной бюджетной базы...")

    monthly_base = complete_monthly_base(
        monthly_base,
        users,
        categories
    )

    print("\nФормирование полной истории расходов...")

    monthly_spend = complete_monthly_spend(
        monthly_spend,
        users,
        categories
    )

    print("\nРасчёт признаков клиентов...")

    category_features = build_category_features(
        monthly_spend
    )

    budget = calculate_budget(
        monthly_base,
        rules
    )

    eligibility = users[["user_id", "segment"]].copy()

    eligibility["segment"] = (
        eligibility["segment"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    eligible_categories = categories.loc[
        categories["eligible"] == 1
    ].copy()

    tables = {
        "monthly_base": monthly_base,
        "monthly_spend": monthly_spend,
        "client_category_features": category_features,
        "budget": budget,
        "eligibility": eligibility,
        "categories": eligible_categories,
    }

    for name, df in tables.items():
        path = PROCESSED_DATA_DIR / f"{name}.parquet"

        df.to_parquet(
            path,
            index=False
        )

        print(
            f"{name}.parquet: "
            f"{len(df):,} строк, "
            f"{len(df.columns)} столбцов"
        )

    print("\nБЮДЖЕТ")

    for column in budget.columns:
        print(
            f"{column}: "
            f"{budget[column].iloc[0]:,.4f}"
        )

    print("\nПайплайн успешно завершён!")


if __name__ == "__main__":
    main()
