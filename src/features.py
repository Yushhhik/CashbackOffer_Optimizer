
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import Config
from .io_utils import RawData, build_eligibility

log = logging.getLogger(__name__)


def _month_period(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.to_period("M")


def monthly_spend(tx: pd.DataFrame) -> pd.DataFrame:
    data = tx.copy()
    data["month"] = pd.to_datetime(data["ts"]).dt.to_period("M")

    result = (
        data.groupby(
            ["user_id", "category_id", "month"],
            as_index=False,
        )["amount_rub"]
        .sum()
        .rename(columns={"amount_rub": "amount"})
    )

    return result


def monthly_base(
    tx: pd.DataFrame,
    categories: pd.DataFrame,
    year: int = 2024,
) -> pd.DataFrame:
    """
    Среднемесячная органическая база за январь-декабрь 2024.
    Категории ограничиваются eligible = 1.
    """

    data = tx.copy()
    data["ts"] = pd.to_datetime(data["ts"], errors="coerce")

    data = data[
        (data["ts"].dt.year == year)
        & (data["amount_rub"] > 0)
    ].copy()

    eligible_ids = set(
        categories.loc[categories["eligible"] == 1, "category_id"]
    )

    data = data[data["category_id"].isin(eligible_ids)]

    if data.empty:
        raise ValueError(
            f"Нет органических транзакций за {year} год "
            "в eligible-категориях"
        )

    result = (
        data.groupby(
            ["user_id", "category_id"],
            as_index=False,
        )["amount_rub"]
        .sum()
        .rename(columns={"amount_rub": "annual_spend"})
    )

    result["monthly_base"] = result["annual_spend"] / 12.0

    return result[
        ["user_id", "category_id", "monthly_base"]
    ]


def seasonal_index(
    monthly: pd.DataFrame,
    shrink: float = 0.5,
) -> pd.DataFrame:
    """
    Сезонный коэффициент категории по месяцам года.
    При недостатке истории возвращает пустую таблицу.
    """

    if monthly.empty or monthly["month"].nunique() < 12:
        return pd.DataFrame(
            columns=["category_id", "moy", "season"]
        )

    data = monthly.copy()
    data["moy"] = data["month"].dt.month

    by_month = (
        data.groupby(
            ["category_id", "moy"],
            as_index=False,
        )["amount"]
        .mean()
    )

    overall = data.groupby("category_id")["amount"].mean()

    by_month["overall"] = by_month["category_id"].map(overall)

    by_month["season"] = (
        1.0
        + shrink * (
            by_month["amount"] / by_month["overall"] - 1.0
        )
    ).clip(0.5, 2.0)

    return by_month[["category_id", "moy", "season"]]


def expected_spend(
    monthly: pd.DataFrame,
    users: pd.DataFrame,
    target_months: list[str],
    lookback_months: int = 6,
    decay: float = 0.85,
    season_shrink: float = 0.5,
    min_expected_spend: float = 1.0,
) -> pd.DataFrame:
    """
    Прогноз среднемесячных трат по клиенту и категории.
    Используются последние доступные месяцы истории.
    """

    if monthly.empty:
        raise ValueError("Нет истории для прогноза")

    data = monthly.copy()
    data["month"] = pd.PeriodIndex(data["month"], freq="M")

    last_month = data["month"].max()
    last_index = last_month.year * 12 + last_month.month

    data["month_index"] = (
        data["month"].dt.year * 12 + data["month"].dt.month
    )

    data = data[
        data["user_id"].isin(users["user_id"])
        & (data["month_index"] >= last_index - lookback_months + 1)
    ].copy()

    if data.empty:
        raise ValueError("Нет наблюдений в окне прогноза")

    season = seasonal_index(monthly, season_shrink)

    data["moy"] = data["month"].dt.month

    if not season.empty:
        data = data.merge(
            season,
            on=["category_id", "moy"],
            how="left",
        )
        data["season"] = data["season"].fillna(1.0)
    else:
        data["season"] = 1.0

    data["weight"] = decay ** (
        last_index - data["month_index"]
    )

    data["adjusted_amount"] = (
        data["amount"] / data["season"] * data["weight"]
    )

    denominator = sum(
        decay ** i for i in range(lookback_months)
    )

    base = (
        data.groupby(
            ["user_id", "category_id"],
            as_index=False,
        )["adjusted_amount"]
        .sum()
    )

    base["expected_monthly_spend"] = (
        base["adjusted_amount"] / denominator
    )

    base = base[
        base["expected_monthly_spend"] >= min_expected_spend
    ]

    # Прогноз одинаков по всем трём месяцам квартала.
    # Это одно квартальное предложение, а не три независимых решения.
    result = base[
        ["user_id", "category_id", "expected_monthly_spend"]
    ].copy()

    result["expected_quarter_spend"] = (
        result["expected_monthly_spend"] * 3
    )

    return result.reset_index(drop=True)


def estimate_response(
    tx: pd.DataFrame,
    offers: pd.DataFrame | None,
    default_elasticity: float = 0.25,
    default_tau: float = 4.0,
) -> pd.DataFrame:
    """
    Оценка отклика на акции по offers_log.

    Для каждой пары клиент-категория сравниваются средние траты
    в месяцах с акцией и без акции. Это приближённая оценка,
    а не причинный эксперимент.
    """

    columns = [
        "category_id",
        "elasticity",
        "tau",
        "n_users",
        "observed_uplift",
    ]

    if offers is None or offers.empty:
        log.warning(
            "Нет offers_log: используется elasticity по умолчанию"
        )
        return pd.DataFrame(columns=columns)

    data = tx.copy()
    data["month"] = pd.to_datetime(data["ts"]).dt.to_period("M").astype(str)

    monthly = (
        data.groupby(
            ["user_id", "category_id", "month"],
            as_index=False,
        )["amount_rub"]
        .sum()
        .rename(columns={"amount_rub": "amount"})
    )

    promo = offers[
        ["user_id", "category_id", "month", "rate_pct"]
    ].copy()

    promo["month"] = promo["month"].astype(str)

    monthly = monthly.merge(
        promo,
        on=["user_id", "category_id", "month"],
        how="left",
    )

    monthly["is_promo"] = monthly["rate_pct"].notna()

    pivot = (
        monthly.groupby(
            ["user_id", "category_id", "is_promo"]
        )["amount"]
        .mean()
        .unstack("is_promo")
    )

    if False not in pivot.columns or True not in pivot.columns:
        return pd.DataFrame(columns=columns)

    pivot = pivot.dropna(subset=[False, True])

    if pivot.empty:
        return pd.DataFrame(columns=columns)

    pivot["uplift"] = (
        pivot[True] / pivot[False].clip(lower=1.0) - 1.0
    )

    observed = (
        pivot.reset_index()
        .groupby("category_id")["uplift"]
        .median()
        .rename("observed_uplift")
    )

    counts = (
        pivot.reset_index()
        .groupby("category_id")["uplift"]
        .size()
        .rename("n_users")
    )

    result = pd.concat(
        [observed, counts],
        axis=1,
    ).reset_index()

    result["elasticity"] = (
        result["observed_uplift"].clip(lower=0.0, upper=0.9)
        / (1.0 - np.exp(-1.0))
    ).clip(0.0, 0.9)

    result["tau"] = default_tau

    return result[columns]


def build_all(
    raw: RawData,
    cfg: Config,
) -> dict[str, pd.DataFrame]:

    year = int(cfg.get("task.base_year", 2024))

    eligibility = build_eligibility(raw)

    if eligibility.empty:
        raise ValueError("Нет клиентов для формирования предложений")

    base = monthly_base(
        raw.transactions,
        raw.categories,
        year,
    )

    monthly = monthly_spend(raw.transactions)

    forecast = expected_spend(
        monthly=monthly,
        users=eligibility,
        target_months=cfg.require("task.target_months"),
        lookback_months=int(
            cfg.get("features.lookback_months", 6)
        ),
        decay=float(cfg.get("features.decay", 0.85)),
        season_shrink=float(
            cfg.get("features.season_shrink", 0.5)
        ),
        min_expected_spend=float(
            cfg.get("features.min_expected_spend", 1.0)
        ),
    )

    response = estimate_response(
        raw.transactions,
        raw.offers,
        default_elasticity=float(
            cfg.get("response.default_elasticity", 0.25)
        ),
        default_tau=float(
            cfg.get("response.default_tau", 4.0)
        ),
    )

    return {
        "monthly_base_2024": base,
        "monthly_spend": monthly,
        "expected_spend": forecast,
        "response": response,
        "eligibility": eligibility,
        "categories": raw.categories.copy(),
    }
