
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
COMPARISON = OUTPUT / "model_comparison"

MODELS = {
    "S-Learner V1": "uplift.parquet",
    "T-Learner": "uplift_tlearner.parquet",
    "Residual Learner": "uplift_residual.parquet",
    "X-Learner": "uplift_xlearner.parquet",
    "S-Learner V2": "uplift_v2.parquet",
    "CatBoost": "uplift_catboost.parquet",
}


def main():
    COMPARISON.mkdir(parents=True, exist_ok=True)

    original_files = {}

    for filename in ["submission.csv", "report.json"]:
        path = OUTPUT / filename
        original_files[filename] = (
            path.read_bytes() if path.exists() else None
        )

    results = []
    all_offers = []
    failures = []

    try:
        for model, filename in MODELS.items():
            print(f"\n{'=' * 60}")
            print(f"ОПТИМИЗАЦИЯ: {model}")
            print("=" * 60)

            model_dir = COMPARISON / filename.removesuffix(".parquet")
            model_dir.mkdir(parents=True, exist_ok=True)

            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.generate_submission",
                        "--model",
                        filename,
                    ],
                    cwd=ROOT,
                    check=True,
                )

                subprocess.run(
                    [
                        sys.executable,
                        "scripts/check_submission.py",
                        "output/submission.csv",
                        "--data",
                        "data/raw",
                    ],
                    cwd=ROOT,
                    check=True,
                )

            except subprocess.CalledProcessError as error:
                failures.append(
                    {
                        "model": model,
                        "error": str(error),
                    }
                )
                continue

            with open(
                OUTPUT / "report.json",
                encoding="utf-8",
            ) as file:
                report = json.load(file)

            offers = pd.DataFrame(report["segment_offers"])

            expected_cashback = offers["expected_cashback"].sum()
            expected_profit = offers["expected_profit"].sum()
            expected_margin = expected_profit + expected_cashback

            results.append(
                {
                    "model": model,
                    "rows": report["rows"],
                    "users": report["users"],
                    "budget": report["budget"],
                    "actual_cost": report["actual_cost"],
                    "budget_utilization_pct": (
                        report["budget_utilization"] * 100
                    ),
                    "incremental_turnover": (
                        report["expected_incremental_turnover"]
                    ),
                    "expected_margin": expected_margin,
                    "expected_cashback": expected_cashback,
                    "expected_profit": expected_profit,
                    "expected_score": report["expected_score"],
                    "profitable_segment_offers": (
                        offers["expected_profit"] > 0
                    ).sum(),
                    "segment_offers": len(offers),
                }
            )

            offers.insert(0, "model", model)
            all_offers.append(offers)

            shutil.copy2(
                OUTPUT / "submission.csv",
                model_dir / "submission.csv",
            )

            report["submission_file"] = str(
                model_dir / "submission.csv"
            )

            with open(
                model_dir / "report.json",
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    report,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

    finally:
        for filename, content in original_files.items():
            path = OUTPUT / filename

            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(content)

    if failures:
        pd.DataFrame(failures).to_csv(
            COMPARISON / "failures.csv",
            index=False,
        )
        print("\nОШИБКИ:")
        print(pd.DataFrame(failures).to_string(index=False))

    if not results:
        raise RuntimeError("Нет успешных результатов оптимизации")

    comparison = pd.DataFrame(results).sort_values(
        "expected_score",
        ascending=False,
    )

    comparison.to_csv(
        COMPARISON / "optimization_comparison.csv",
        index=False,
    )

    comparison.to_parquet(
        COMPARISON / "optimization_comparison.parquet",
        index=False,
    )

    offers_comparison = pd.concat(
        all_offers,
        ignore_index=True,
    )

    offers_comparison.to_csv(
        COMPARISON / "segment_offers_comparison.csv",
        index=False,
    )

    print("\n1. СРАВНЕНИЕ ПО SCORE")
    print(
        comparison[
            [
                "model",
                "rows",
                "actual_cost",
                "budget_utilization_pct",
                "incremental_turnover",
                "expected_score",
            ]
        ].round(2).to_string(index=False)
    )

    print("\n2. СРАВНЕНИЕ ПО ПРИБЫЛИ")
    print(
        comparison.sort_values(
            "expected_profit",
            ascending=False,
        )[
            [
                "model",
                "expected_margin",
                "expected_cashback",
                "expected_profit",
                "profitable_segment_offers",
            ]
        ].round(2).to_string(index=False)
    )

    print("\n3. ВЫБРАННЫЕ ПРЕДЛОЖЕНИЯ")
    print(
        offers_comparison[
            [
                "model",
                "segment",
                "category_id",
                "rate_pct",
                "cost",
                "expected_profit",
                "score",
            ]
        ].round(2).to_string(index=False)
    )

    print("\n4. ЛУЧШИЕ МОДЕЛИ")
    print(
        "По Score:",
        comparison.iloc[0]["model"],
    )

    print(
        "По прибыли:",
        comparison.loc[
            comparison["expected_profit"].idxmax(),
            "model",
        ],
    )

    print("\nРезультаты сохранены:", COMPARISON)
    print("Исходный submission восстановлен")


if __name__ == "__main__":
    main()
