from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.budget import (
    check_budget,
    compute_budget,
    submission_cost,
)
from src.config import Config
from src.constraints import (
    ALLOWED_RATES,
    MAX_CATEGORIES_PER_USER,
    MIN_SUBMISSION_ROWS,
    SUBMISSION_SEP,
    validate_constraints,
)
from src.io_utils import read_table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Проверка готового submission.csv"
    )

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--file", default=None)

    parser.add_argument("--assignment", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    cfg = Config.from_file(args.config)
    processed = cfg.processed_dir()

    path = (
        Path(args.file)
        if args.file
        else cfg.out_path("submission_file")
    )

    if not path.exists():
        print(f"Файл не найден: {path}")
        return 1

    sep = cfg.get(
        "io.submission_sep",
        SUBMISSION_SEP,
    )

    submission = pd.read_csv(path, sep=sep)

    base = read_table(processed, "monthly_base")
    eligibility = read_table(processed, "eligibility")
    if args.assignment:
        assignment = pd.read_parquet(processed / args.assignment)
        if (assignment["user_id"].duplicated().any()
                or assignment[["user_id", "segment"]].isna().any().any()
                or set(assignment["user_id"]) != set(eligibility["user_id"])):
            raise ValueError("Некорректная сегментация клиентов")
        eligibility = assignment[["user_id", "segment"]].copy()
    categories = read_table(processed, "categories")

    rates = tuple(
        int(x)
        for x in cfg.get("task.allowed_rates", ALLOWED_RATES)
    )

    max_categories = int(
        cfg.get(
            "task.max_categories_per_user",
            MAX_CATEGORIES_PER_USER,
        )
    )

    min_rows = int(
        cfg.get(
            "task.min_submission_rows",
            MIN_SUBMISSION_ROWS,
        )
    )

    months = int(cfg.get("budget.months", 3))

    budget_info = compute_budget(
        base=base,
        rate=float(cfg.require("budget.rate")),
        months=months,
    )

    budget = float(budget_info["budget"])

    errors = validate_constraints(
        sub=submission,
        users=eligibility,
        categories=categories,
        rates=rates,
        max_categories=max_categories,
        min_rows=min_rows,
    )

    errors.extend(
        check_budget(
            submission,
            base,
            budget,
            months=months,
        )
    )

    cost, missing_base = submission_cost(
        submission,
        base,
        months=months,
    )

    utilization = cost / budget if budget > 0 else 0.0

    print(f"Файл: {path}")
    print(f"Количество строк: {len(submission)}")
    print(f"Количество клиентов: {submission['user_id'].nunique()}")
    print(f"Стоимость предложений: {cost:,.2f} руб.")
    print(f"Бюджет: {budget:,.2f} руб.")
    print(f"Использование бюджета: {utilization:.2%}")
    print(f"Строк без записи в базе: {missing_base}")

    if errors:
        print("\nОШИБКИ:")
        for error in errors:
            print(f"- {error}")
        return 1

    print("\nOK: submission.csv прошёл проверки")
    return 0


if __name__ == "__main__":
    sys.exit(main())
