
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
from src.optimizer import (
    build_candidates,
    expand_segment_offers,
    optimize,
)

log = logging.getLogger("generate_submission")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Генерация квартального cashback submission"
    )

    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    started = time.time()
    cfg = Config.from_file(args.config)
    processed = cfg.processed_dir()

    log.info("Загрузка подготовленных таблиц")

    base = read_table(processed, "monthly_base_2024")
    expected = read_table(processed, "expected_spend")
    eligibility = read_table(processed, "eligibility")
    categories = read_table(processed, "categories")
    response = read_table(processed, "response")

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

    log.info("Расчёт квартального бюджета")

    budget_info = compute_budget(
        base=base,
        rate=float(cfg.require("budget.rate")),
        months=months,
    )

    budget = float(budget_info["budget"])

    log.info("Бюджет: %.2f руб.", budget)

    log.info("Формирование кандидатов по сегментам")

    candidates = build_candidates(
        expected=expected,
        base=base,
        eligibility=eligibility,
        categories=categories,
        response=response,
    )

    result = optimize(
        candidates=candidates,
        budget=budget,
        rates=rates,
        max_categories=max_categories,
        months=months,
        safety_margin=float(
            cfg.get("optimizer.safety_margin", 0.02)
        ),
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

    segment_report = (
        result.segment_offers
        .sort_values(["segment", "category_id"])
        .to_dict(orient="records")
    )

    report = {
        "submission_file": str(output_path),
        "rows": int(len(submission)),
        "users": int(submission["user_id"].nunique()),
        "segments": int(eligibility["segment"].nunique()),
        "budget": budget,
        "actual_cost": float(cost),
        "budget_utilization": (
            float(cost / budget) if budget > 0 else None
        ),
        "optimizer_spent": float(result.spent),
        "expected_incremental_turnover": float(
            result.expected_gain
        ),
        "expected_score": float(result.expected_score),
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

    log.info("Submission сохранён: %s", output_path)
    log.info("Строк: %d", len(submission))
    log.info("Стоимость: %.2f руб.", cost)
    log.info("Использование бюджета: %.1f%%", cost / budget * 100)

    print(
        f"OK: создано {len(submission)} строк; "
        f"бюджет использован на {cost / budget:.1%}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
