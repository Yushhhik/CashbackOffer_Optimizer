
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constraints import ALLOWED_RATES, MAX_CATEGORIES_PER_USER

log = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    segment_offers: pd.DataFrame
    spent: float
    budget: float
    expected_gain: float
    expected_score: float
    n_candidates: int


def build_candidates(
    expected: pd.DataFrame,
    base: pd.DataFrame,
    eligibility: pd.DataFrame,
    categories: pd.DataFrame,
    response: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Формирует кандидатов segment-category.

    Все клиенты сегмента получают одинаковую ставку категории.
    """

    users = eligibility[["user_id", "segment"]].drop_duplicates()

    exp = expected.merge(
        users,
        on="user_id",
        how="inner",
    )

    exp_agg = (
        exp.groupby(
            ["segment", "category_id"],
            as_index=False,
        )["expected_monthly_spend"]
        .sum()
    )

    base_users = base.merge(
        users,
        on="user_id",
        how="inner",
    )

    base_agg = (
        base_users.groupby(
            ["segment", "category_id"],
            as_index=False,
        )["monthly_base"]
        .sum()
    )

    candidates = exp_agg.merge(
        base_agg,
        on=["segment", "category_id"],
        how="left",
    )

    candidates["monthly_base"] = (
        candidates["monthly_base"].fillna(0.0)
    )

    category_columns = [
        "category_id",
        "m_c",
        "r_max_pct",
        "eligible",
    ]

    candidates = candidates.merge(
        categories[category_columns],
        on="category_id",
        how="inner",
    )

    candidates = candidates[
        candidates["eligible"] == 1
    ].copy()

    candidates["m_c"] = pd.to_numeric(
        candidates["m_c"], errors="coerce"
    )

    candidates["r_max_pct"] = pd.to_numeric(
        candidates["r_max_pct"], errors="coerce"
    )

    candidates = candidates.dropna(
        subset=["m_c", "r_max_pct"]
    )

    candidates["elasticity"] = 0.25
    candidates["tau"] = 4.0

    if response is not None and not response.empty:
        response_data = response[
            ["category_id", "elasticity", "tau"]
        ].drop_duplicates("category_id")

        candidates = candidates.merge(
            response_data,
            on="category_id",
            how="left",
            suffixes=("", "_estimated"),
        )

        candidates["elasticity"] = (
            candidates["elasticity_estimated"]
            .fillna(candidates["elasticity"])
        )

        candidates["tau"] = (
            candidates["tau_estimated"]
            .fillna(candidates["tau"])
        )

        candidates = candidates.drop(
            columns=[
                "elasticity_estimated",
                "tau_estimated",
            ],
        )

    candidates["elasticity"] = candidates[
        "elasticity"
    ].clip(0.0, 0.9)

    candidates["tau"] = candidates["tau"].clip(lower=0.01)

    return candidates.reset_index(drop=True)


def optimize(
    candidates: pd.DataFrame,
    budget: float,
    rates=ALLOWED_RATES,
    max_categories: int = MAX_CATEGORIES_PER_USER,
    months: int = 3,
    safety_margin: float = 0.02,
) -> OptimizationResult:
    """
    Жадная оптимизация предложений по сегментам.

    Score = m_c * incremental_turnover - 0.7 * cashback_cost

    incremental_turnover:
        expected_monthly_spend * 3 * elasticity
        * (1 - exp(-rate_pct / tau))
    """

    if budget <= 0:
        raise ValueError("Бюджет должен быть положительным")

    if candidates.empty:
        raise ValueError("Нет кандидатов для оптимизации")

    rates = sorted(set(int(x) for x in rates))

    rows = []

    for row in candidates.itertuples(index=False):
        for rate in rates:
            if rate > row.r_max_pct:
                continue

            incremental = (
                row.expected_monthly_spend
                * months
                * row.elasticity
                * (1.0 - np.exp(-rate / row.tau))
            )

            cost = (
                row.monthly_base
                * rate / 100.0
                * months
            )

            score = row.m_c * incremental - 0.7 * cost

            if cost <= 0 or score <= 0:
                continue

            rows.append({
                "segment": row.segment,
                "category_id": int(row.category_id),
                "rate_pct": int(rate),
                "incremental_turnover": float(incremental),
                "cost": float(cost),
                "score": float(score),
                "efficiency": float(score / cost),
            })

    options = pd.DataFrame(rows)

    if options.empty:
        raise ValueError(
            "Нет прибыльных кандидатов. Проверьте отклик, "
            "ставки и данные по категориям."
        )

    # Для каждой пары сегмент-категория оставляем
    # ставку с максимальным Score на рубль затрат.
    options = (
        options.sort_values(
            ["segment", "category_id", "efficiency", "score"],
            ascending=[True, True, False, False],
        )
        .drop_duplicates(
            ["segment", "category_id"],
            keep="first",
        )
    )

    options = options.sort_values(
        ["efficiency", "score"],
        ascending=False,
    )

    cap = budget * (1.0 - safety_margin)
    spent = 0.0

    segment_counts = {}
    selected = []

    for row in options.itertuples(index=False):
        segment = row.segment

        if segment_counts.get(segment, 0) >= max_categories:
            continue

        if spent + row.cost > cap:
            continue

        selected.append(row)

        spent += row.cost
        segment_counts[segment] = (
            segment_counts.get(segment, 0) + 1
        )

    if not selected:
        raise ValueError(
            "Не удалось выбрать ни одного предложения в рамках бюджета"
        )

    result = pd.DataFrame([
        {
            "segment": x.segment,
            "category_id": x.category_id,
            "rate_pct": x.rate_pct,
            "incremental_turnover": x.incremental_turnover,
            "cost": x.cost,
            "score": x.score,
        }
        for x in selected
    ])

    return OptimizationResult(
        segment_offers=result.reset_index(drop=True),
        spent=float(result["cost"].sum()),
        budget=float(budget),
        expected_gain=float(
            result["incremental_turnover"].sum()
        ),
        expected_score=float(result["score"].sum()),
        n_candidates=int(len(options)),
    )


def expand_segment_offers(
    segment_offers: pd.DataFrame,
    eligibility: pd.DataFrame,
) -> pd.DataFrame:
    """
    Разворачивает сегментные предложения на клиентский формат.
    """

    users = eligibility[["user_id", "segment"]].drop_duplicates()

    result = users.merge(
        segment_offers[["segment", "category_id", "rate_pct"]],
        on="segment",
        how="inner",
    )

    result = result[
        ["user_id", "category_id", "rate_pct"]
    ].copy()

    result["category_id"] = result["category_id"].astype(int)
    result["rate_pct"] = result["rate_pct"].astype(int)

    return result.sort_values(
        ["user_id", "category_id"]
    ).reset_index(drop=True)
