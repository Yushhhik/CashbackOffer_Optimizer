from __future__ import annotations

import argparse
import json
import logging
import sys
import time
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
    SUBMISSION_COLUMNS,
    SUBMISSION_SEP,
    validate_constraints,
)

from src.io_utils import read_table
from src.ml_optimizer import optimize_ml
from src.optimizer import expand_segment_offers


log = logging.getLogger("generate_submission")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Генерация квартального cashback submission"
    )

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default="uplift.parquet")
    parser.add_argument(
        "--cashback-weight",
        type=float,
        default=None
    )

    parser.add_argument("--assignment", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    started = time.time()

    cfg = Config.from_file(args.config)
    processed = cfg.processed_dir()

    log.info("Загрузка подготовленных таблиц")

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
    uplift = pd.read_parquet(processed / args.model)

    rates = tuple(
        int(x)
        for x in cfg.get(
            "task.allowed_rates",
            ALLOWED_RATES
        )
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

    cashback_weight = (
        args.cashback_weight
        if args.cashback_weight is not None
        else float(
            cfg.get("optimizer.cashback_weight", 0.7)
        )
    )

    score_weight = float(
        cfg.get("pipeline.score_weight", 0.7)
    )

    if not 0 <= cashback_weight <= 1:
        raise ValueError(
            "cashback_weight должен быть от 0 до 1"
        )

    if not 0 <= score_weight <= 1:
        raise ValueError(
            "score_weight должен быть от 0 до 1"
        )

    log.info("Расчёт квартального бюджета")

    budget_info = compute_budget(
        base=base,
        rate=float(cfg.require("budget.rate")),
        months=months,
    )

    budget = float(budget_info["budget"])

    log.info("Бюджет: %.2f руб.", budget)
    log.info(
        "Коэффициент оптимизации: %.2f",
        cashback_weight
    )

    log.info("Формирование кандидатов по сегментам")

    result = optimize_ml(
        uplift=uplift,
        base=base,
        users=eligibility,
        categories=categories,
        budget=budget,
        rates=rates,
        max_categories=max_categories,
        months=months,
        safety_margin=float(
            cfg.get("optimizer.safety_margin", 0.02)
        ),
        min_rows=min_rows,
        cashback_weight=cashback_weight,
    )

    log.info(
        "Оптимизация завершена: %d предложений сегмент-категория",
        len(result.segment_offers),
    )

    log.info("Разворачивание предложений на клиентов")

    submission = expand_segment_offers(
        result.segment_offers,
        eligibility,
    )

    submission = submission[SUBMISSION_COLUMNS]

    submission = submission.sort_values(
        ["user_id", "category_id"]
    ).reset_index(drop=True)

    sep = cfg.get(
        "io.submission_sep",
        SUBMISSION_SEP,
    )

    log.info("Проверка ограничений")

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

    if missing_base:
        log.warning(
            "%d строк не имеют записи в базе 2024; "
            "для них стоимость равна нулю по правилам кейса",
            missing_base,
        )

    if errors:
        raise RuntimeError(
            "Сабмит не прошёл проверку:\n- "
            + "\n- ".join(errors)
        )

    output_path = cfg.out_path("submission_file")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    submission.to_csv(
        output_path,
        sep=sep,
        index=False,
    )

    expected_profit = float(
        result.segment_offers["expected_profit"].sum()
    )

    expected_cashback = float(
        result.segment_offers["expected_cashback"].sum()
    )

    expected_score = (
        expected_profit
        + (1 - score_weight) * expected_cashback
    )

    segment_report = result.segment_offers.copy()

    segment_report["optimization_score"] = (
        segment_report["score"]
    )

    segment_report["score"] = (
        segment_report["expected_profit"]
        + (1 - score_weight)
        * segment_report["expected_cashback"]
    )

    segment_report = (
        segment_report
        .sort_values(["segment", "category_id"])
        .to_dict(orient="records")
    )

    report = {
        "model": args.model,
        "assignment": args.assignment or "eligibility.parquet",
        "cashback_weight": cashback_weight,
        "score_weight": score_weight,
        "submission_file": str(output_path),
        "rows": int(len(submission)),
        "users": int(submission["user_id"].nunique()),
        "segments": int(
            eligibility["segment"].nunique()
        ),
        "budget": budget,
        "actual_cost": float(cost),
        "budget_utilization": (
            float(cost / budget)
            if budget > 0
            else None
        ),
        "optimizer_spent": float(result.spent),
        "expected_incremental_turnover": float(
            result.expected_gain
        ),
        "optimization_score": float(
            result.expected_score
        ),
        "expected_score": expected_score,
        "expected_profit": expected_profit,
        "expected_cashback": expected_cashback,
        "expected_incremental_margin": (
            expected_profit + expected_cashback
        ),
        "segment_offers": segment_report,
        "rate_distribution": {
            str(k): int(v)
            for k, v in submission["rate_pct"]
            .value_counts()
            .sort_index()
            .items()
        },
        "runtime_seconds": round(
            time.time() - started,
            2,
        ),
    }

    report_path = cfg.out_path("report_file")

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    log.info(
        "Submission сохранён: %s",
        output_path
    )

    log.info(
        "Отчёт сохранён: %s",
        report_path
    )

    log.info("Строк: %d", len(submission))
    log.info("Стоимость: %.2f руб.", cost)

    utilization = (
        cost / budget if budget > 0 else 0.0
    )

    log.info(
        "Использование бюджета: %.1f%%",
        utilization * 100
    )

    log.info(
        "Дополнительный оборот: %.2f руб.",
        result.expected_gain
    )

    log.info(
        "Прогнозируемый кешбэк: %.2f руб.",
        expected_cashback
    )

    log.info(
        "Прогнозируемая прибыль: %.2f руб.",
        expected_profit
    )

    log.info(
        "Прогнозируемый Score: %.2f руб.",
        expected_score
    )

    print(
        f"OK: создано {len(submission)} строк; "
        f"бюджет использован на {utilization:.1%}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
