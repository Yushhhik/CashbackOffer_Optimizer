
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

from src.optimizer import OptimizationResult


def optimize_ml(
    uplift,
    base,
    users,
    categories,
    budget,
    rates,
    max_categories=3,
    months=3,
    safety_margin=0.02,
    min_rows=300,
    cashback_weight=0.7,
):
    keys = ["user_id", "category_id"]

    if users.user_id.duplicated().any() or users.segment.isna().any():
        raise ValueError("Некорректная сегментация")

    allowed = (
        categories.loc[
            categories.eligible.eq(1),
            ["category_id", "m_c", "r_max_pct"],
        ]
        .merge(
            pd.DataFrame({"rate_pct": rates}),
            how="cross",
        )
    )

    allowed = allowed.loc[
        allowed.rate_pct.le(allowed.r_max_pct)
    ]

    expected = users[["user_id", "segment"]].merge(
        allowed,
        how="cross",
    )

    data = expected.merge(
        uplift.drop(columns="m_c"),
        on=keys + ["rate_pct"],
        how="left",
        validate="one_to_one",
    )

    data = data.merge(
        base[keys + ["monthly_base"]],
        on=keys,
        how="left",
        validate="many_to_one",
    )

    cols = [
        "cate_pred",
        "pred_spend_without_offer",
        "monthly_base",
        "m_c",
    ]

    if not np.isfinite(data[cols].to_numpy(dtype=float)).all():
        raise ValueError(
            "Неполные или некорректные прогнозы/база"
        )

    if (
        data.monthly_base.lt(0)
        | data.pred_spend_without_offer.lt(0)
        | (
            data.pred_spend_without_offer + data.cate_pred
        ).lt(-1e-6)
    ).any():
        raise ValueError("Отрицательные расходы или база")

    data["incremental_turnover"] = (
        months * data.cate_pred
    )

    data["cost"] = (
        months * data.monthly_base * data.rate_pct / 100
    )

    data["expected_cashback"] = (
        months
        * (
            data.pred_spend_without_offer + data.cate_pred
        ).clip(lower=0)
        * data.rate_pct
        / 100
    )

    data["score"] = (
        data.m_c * data.incremental_turnover
        - cashback_weight * data.expected_cashback
    )

    data["expected_profit"] = (
        data.m_c * data.incremental_turnover
        - data.expected_cashback
    )

    options = (
        data.groupby(
            ["segment", "category_id", "rate_pct"],
            as_index=False,
        )
        .agg(
            incremental_turnover=("incremental_turnover", "sum"),
            cost=("cost", "sum"),
            expected_cashback=("expected_cashback", "sum"),
            score=("score", "sum"),
            expected_profit=("expected_profit", "sum"),
            rows=("user_id", "size"),
        )
    )

    n = len(options)

    matrix = [
        options.cost.to_numpy(),
        options.rows.to_numpy(),
    ]

    lower = [-np.inf, min_rows or 0]
    upper = [budget * (1 - safety_margin), np.inf]

    # Ограничение: не более max_categories предложений на сегмент.
    for _, group in options.groupby("segment"):
        mask = np.zeros(n)
        mask[group.index] = 1

        matrix.append(mask)
        lower.append(0)
        upper.append(max_categories)

    # Ограничение: одна ставка на пару сегмент-категория.
    for _, group in options.groupby(["segment", "category_id"]):
        mask = np.zeros(n)
        mask[group.index] = 1

        matrix.append(mask)
        lower.append(0)
        upper.append(1)

    result = milp(
        -options.score.to_numpy(),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(
            csr_matrix(np.array(matrix)),
            lower,
            upper,
        ),
        options={"time_limit": 60},
    )

    if result.x is None or not result.success:
        raise RuntimeError(
            f"Оптимизация не завершена: {result.message}"
        )

    selected = options.loc[
        result.x > 0.5
    ].reset_index(drop=True)

    return OptimizationResult(
        selected,
        float(selected.cost.sum()),
        budget,
        float(selected.incremental_turnover.sum()),
        float(selected.score.sum()),
        n,
    )
