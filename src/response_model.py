
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def build_experiment_panel(
    users: pd.DataFrame,
    categories: pd.DataFrame,
    monthly_spend: pd.DataFrame,
    offers: pd.DataFrame
) -> pd.DataFrame:

    months = pd.period_range(
        "2025-01",
        "2025-09",
        freq="M"
    )

    eligible_categories = categories.loc[
        categories["eligible"] == 1,
        "category_id"
    ].unique()

    panel = pd.MultiIndex.from_product(
        [
            users["user_id"].unique(),
            eligible_categories,
            months
        ],
        names=[
            "user_id",
            "category_id",
            "month"
        ]
    ).to_frame(index=False)

    spend = monthly_spend.copy()

    spend["month"] = (
        spend["month"].astype(str)
    )

    panel["month"] = (
        panel["month"].astype(str)
    )

    spend = spend.rename(
        columns={"amount": "spend", "spend_rub": "spend"}
    )

    panel = panel.merge(
        spend[
            [
                "user_id",
                "category_id",
                "month",
                "spend"
            ]
        ],
        on=[
            "user_id",
            "category_id",
            "month"
        ],
        how="left"
    )

    panel["spend"] = (
        panel["spend"].fillna(0.0)
    )

    treatment = offers.copy()

    treatment["month"] = (
        treatment["month"].astype(str)
    )

    panel = panel.merge(
        treatment[
            [
                "user_id",
                "category_id",
                "month",
                "rate_pct"
            ]
        ],
        on=[
            "user_id",
            "category_id",
            "month"
        ],
        how="left",
        validate="one_to_one"
    )

    panel["treated"] = (
        panel["rate_pct"].notna().astype(int)
    )

    return panel


def estimate_category_response(
    panel: pd.DataFrame,
    categories: pd.DataFrame,
    min_users: int = 30,
    max_elasticity: float = 0.9,
    default_tau: float = 4.0
) -> pd.DataFrame:

    results = []

    for category_id, group in panel.groupby(
        "category_id"
    ):

        control = group[
            group["treated"] == 0
        ]

        treatment = group[
            group["treated"] == 1
        ]

        if (
            len(control) < min_users
            or len(treatment) < min_users
        ):
            continue

        control_mean = (
            control["spend"].mean()
        )

        if control_mean <= 0:
            continue

        by_rate = []

        for rate, treated_group in treatment.groupby(
            "rate_pct"
        ):

            if len(treated_group) < min_users:
                continue

            treatment_mean = (
                treated_group["spend"].mean()
            )

            uplift = (
                treatment_mean / control_mean
            ) - 1.0

            uplift = max(
                -1.0,
                float(uplift)
            )

            by_rate.append({
                "rate_pct": int(rate),
                "uplift": uplift,
                "n_treated": int(len(treated_group))
            })

        if not by_rate:
            continue

        category = categories.loc[
            categories["category_id"] == category_id
        ].iloc[0]

        results.append({
            "category_id": int(category_id),
            "control_mean": float(control_mean),
            "observed_uplift": float(
                np.average(
                    [x["uplift"] for x in by_rate],
                    weights=[
                        x["n_treated"]
                        for x in by_rate
                    ]
                )
            ),
            "n_control": int(len(control)),
            "n_treated": int(len(treatment)),
            "rate_results": by_rate,
            "margin": float(category["m_c"]),
            "tau": float(default_tau)
        })

    return pd.DataFrame(results)


def response_for_rate(
    observed_uplift: float,
    assigned_rate: float,
    max_elasticity: float = 0.9,
    tau: float = 4.0
) -> float:

    if assigned_rate <= 0:
        return 0.0

    saturation = (
        1.0 - np.exp(-assigned_rate / tau)
    )

    if saturation <= 0:
        return 0.0

    elasticity = (
        observed_uplift / saturation
    )

    return float(
        np.clip(
            elasticity,
            0.0,
            max_elasticity
        )
    )
