import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from src.config import Config


ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print("\nЗапуск:", " ".join(args), flush=True)

    subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=True
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["full", "inference"],
        default="full"
    )

    parser.add_argument(
        "--strategy",
        choices=[
            "balanced",
            "bank_score",
            "uplift_balanced",
            "max_score",
            "max_profit"
        ],
        default=None
    )

    args = parser.parse_args()

    cfg = Config.from_file(ROOT / "config.yaml")

    strategy = args.strategy or cfg.require(
        "pipeline.default_strategy"
    )

    weight = float(
        cfg.require(
            f"pipeline.strategies.{strategy}.cashback_weight"
        )
    )

    model_file = cfg.require("pipeline.model_file")

    print("=" * 60)
    print("CASHBACK OFFER OPTIMIZER")
    print("=" * 60)
    print("Режим:", args.mode)
    print("Стратегия:", strategy)
    print("Модель: S-Learner V2")
    print("Коэффициент оптимизации:", weight)

    if args.mode == "full":
        run("-m", "scripts.build_features")
        run("-m", "scripts.build_training_data")
        run("-m", "scripts.build_recent_features")
        run("-m", "scripts.train_final")

    model_path = cfg.processed_dir() / model_file

    if not model_path.exists():
        raise FileNotFoundError(
            f"Прогнозы не найдены: {model_path}. "
            "Запустите pipeline в режиме full."
        )

    run(
        "-m",
        "scripts.build_final_segments",
        "--strategy",
        strategy
    )

    assignment = f"final_segments/{strategy}.parquet"

    run(
        "-m",
        "scripts.generate_submission",
        "--model",
        model_file,
        "--cashback-weight",
        str(weight),
        "--assignment",
        assignment
    )

    run(
        "-m",
        "scripts.validate_submission",
        "--assignment",
        assignment
    )

    run(
        "scripts/check_submission.py",
        str(cfg.out_path("submission_file")),
        "--data",
        str(cfg.raw_path("users_file").parent)
    )

    report = json.loads(
        cfg.out_path("report_file").read_text(
            encoding="utf-8"
        )
    )

    print("\n" + "=" * 60)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("=" * 60)

    print("Стратегия:", strategy)
    print("Клиентов:", report["users"])
    print("Предложений:", report["rows"])
    print("Сегментов:", report["segments"])

    print(
        f"Бюджет: {report['budget']:,.2f} руб."
    )

    print(
        f"Использовано: {report['actual_cost']:,.2f} руб."
    )

    print(
        f"Использование бюджета: "
        f"{report['budget_utilization']:.2%}"
    )

    print(
        f"Дополнительный оборот: "
        f"{report['expected_incremental_turnover']:,.2f} руб."
    )

    print(
        f"Прогнозируемый кешбэк: "
        f"{report['expected_cashback']:,.2f} руб."
    )

    print(
        f"Прогнозируемая прибыль: "
        f"{report['expected_profit']:,.2f} руб."
    )

    print(
        f"Прогнозируемый Score: "
        f"{report['expected_score']:,.2f} руб."
    )

    archive = (
        cfg.out_path("submission_file").parent
        / "strategies"
        / strategy
    )

    archive.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copyfile(
        cfg.out_path("submission_file"),
        archive / "submission.csv"
    )

    shutil.copyfile(
        cfg.out_path("report_file"),
        archive / "report.json"
    )

    shutil.copyfile(
        cfg.processed_dir() / assignment,
        archive / "assignment.parquet"
    )

    print("Результаты стратегии:", archive)
    print("\nPipeline успешно завершён")


if __name__ == "__main__":
    main()