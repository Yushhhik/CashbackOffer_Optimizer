
from src.ml_data import load_uplift, load_ml_file


def main():
    uplift = load_uplift()

    print("UPLIFT:")
    print("Строк:", len(uplift))
    print("Колонки:", uplift.columns.tolist())
    print(uplift.head())

    print("\nКоличество клиентов:", uplift["user_id"].nunique())
    print("Количество категорий:", uplift["category_id"].nunique())
    print("Варианты ставок:", sorted(uplift["rate_pct"].unique()))

    for filename in [
        "monthly_base.parquet",
        "budget.parquet",
        "model_metrics.parquet",
        "feature_importance.parquet",
        "treatment_support.parquet",
        "training_data.parquet",
    ]:
        df = load_ml_file(filename)
        print(f"\n{filename}: {df.shape}")
        print("Колонки:", df.columns.tolist())


if __name__ == "__main__":
    main()
