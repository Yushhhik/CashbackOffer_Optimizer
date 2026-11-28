
import pandas as pd

from src.budget import compute_budget
from src.constraints import validate_constraints
from src.optimizer import (
    build_candidates,
    expand_segment_offers,
    optimize,
)


def test_segment_pipeline_smoke():
    n_users = 400

    users = pd.DataFrame({
        "user_id": range(1, n_users + 1),
        "segment": ["mass"] * n_users,
    })

    # Десять категорий позволяют проверить,
    # что бюджет может покрыть несколько категорий.
    categories = pd.DataFrame({
        "category_id": range(1, 11),
        "eligible": [1] * 10,
        "m_c": [0.6] * 10,
        "r_max_pct": [10] * 10,
    })

    expected_rows = []
    base_rows = []

    for user_id in users["user_id"]:
        for category_id in categories["category_id"]:
            expected_rows.append({
                "user_id": user_id,
                "category_id": category_id,
                "expected_monthly_spend": 100.0,
            })

            base_rows.append({
                "user_id": user_id,
                "category_id": category_id,
                "monthly_base": 100.0,
            })

    expected = pd.DataFrame(expected_rows)
    base = pd.DataFrame(base_rows)

    budget = compute_budget(
        base,
        rate=0.0025,
        months=3,
    )["budget"]

    candidates = build_candidates(
        expected=expected,
        base=base,
        eligibility=users,
        categories=categories,
        response=None,
    )

    # Явно задаём положительный отклик для smoke-теста.
    candidates["elasticity"] = 0.9
    candidates["tau"] = 4.0

    result = optimize(
        candidates,
        budget=budget,
        max_categories=3,
        months=3,
        safety_margin=0,
    )

    submission = expand_segment_offers(
        result.segment_offers,
        users,
    )

    assert len(submission) >= 300
    assert set(submission.columns) == {
        "user_id",
        "category_id",
        "rate_pct",
    }

    assert submission["user_id"].nunique() == n_users

    errors = validate_constraints(
        submission,
        users,
        categories,
        min_rows=300,
    )

    assert errors == []
    assert result.spent <= budget + 1e-6
