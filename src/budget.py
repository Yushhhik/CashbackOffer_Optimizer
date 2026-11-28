
from __future__ import annotations

import numpy as np
import pandas as pd


def _check_base(base: pd.DataFrame) -> None:
    required = {"user_id", "category_id", "monthly_base"}
    missing = required - set(base.columns)

    if missing:
        raise ValueError(
            f"В базе отсутствуют колонки: {sorted(missing)}"
        )

    if base.duplicated(["user_id", "category_id"]).any():
        raise ValueError(
            "В базе есть дубли пар user_id + category_id"
        )


def compute_budget(
    base: pd.DataFrame,
    rate: float = 0.0025,
    months: int = 3,
    eligible_ids=None,
) -> dict:
    _check_base(base)

    if not np.isfinite(rate) or rate < 0:
        raise ValueError("Некорректная ставка бюджета")

    if months <= 0:
        raise ValueError("months должен быть положительным")

    df = base.copy()

    if eligible_ids is not None:
        df = df[df["user_id"].isin(set(eligible_ids))]

    monthly_total = float(df["monthly_base"].sum())
    quarterly_base = monthly_total * months
    budget = quarterly_base * rate

    return {
        "monthly_base_total": monthly_total,
        "quarterly_base": quarterly_base,
        "rate": float(rate),
        "months": int(months),
        "budget": float(budget),
    }


def submission_cost(
    sub: pd.DataFrame,
    base: pd.DataFrame,
    months: int = 3,
) -> tuple[float, int]:
    _check_base(base)

    required = {"user_id", "category_id", "rate_pct"}
    missing = required - set(sub.columns)

    if missing:
        raise ValueError(
            f"В submission отсутствуют колонки: {sorted(missing)}"
        )

    if months <= 0:
        raise ValueError("months должен быть положительным")

    merged = sub.merge(
        base[["user_id", "category_id", "monthly_base"]],
        on=["user_id", "category_id"],
        how="left",
        validate="many_to_one",
    )

    n_missing = int(merged["monthly_base"].isna().sum())

    rate = pd.to_numeric(
        merged["rate_pct"],
        errors="coerce",
    )

    if rate.isna().any() or not np.isfinite(rate).all():
        raise ValueError("Некорректные значения rate_pct")

    if (rate < 0).any():
        raise ValueError("Ставка не может быть отрицательной")

    cost = float(
        (
            merged["monthly_base"].fillna(0.0)
            * rate / 100.0
            * months
        ).sum()
    )

    return cost, n_missing


def check_budget(
    sub: pd.DataFrame,
    base: pd.DataFrame,
    budget: float,
    months: int = 3,
    tol: float = 1e-6,
) -> list[str]:
    if not np.isfinite(budget) or budget < 0:
        return ["Некорректное значение бюджета"]

    cost, _ = submission_cost(
        sub,
        base,
        months=months,
    )

    if cost > budget + tol:
        return [
            f"Бюджет превышен: затраты {cost:.2f} > бюджет {budget:.2f}"
        ]

    return []
