
import pandas as pd

from src.budget import (
    check_budget,
    compute_budget,
    submission_cost,
)
from src.constraints import validate_constraints


def make_base():
    return pd.DataFrame({
        "user_id": [1, 1, 2, 2],
        "category_id": [10, 20, 10, 20],
        "monthly_base": [1000.0, 500.0, 2000.0, 1000.0],
    })


def make_users():
    return pd.DataFrame({
        "user_id": [1, 2],
        "segment": ["mass", "mass"],
    })


def make_categories():
    return pd.DataFrame({
        "category_id": [10, 20, 30],
        "eligible": [1, 1, 0],
        "m_c": [0.4, 0.3, 0.2],
        "r_max_pct": [5, 10, 10],
    })


def test_budget_formula():
    info = compute_budget(
        make_base(),
        rate=0.0025,
        months=3,
    )

    expected = (4500.0 * 3) * 0.0025
    assert abs(info["budget"] - expected) < 1e-9


def test_budget_for_selected_users():
    info = compute_budget(
        make_base(),
        rate=0.0025,
        months=3,
        eligible_ids=[1],
    )

    expected = (1500.0 * 3) * 0.0025
    assert abs(info["budget"] - expected) < 1e-9


def test_quarter_submission_cost():
    sub = pd.DataFrame({
        "user_id": [1, 2],
        "category_id": [10, 10],
        "rate_pct": [5, 1],
    })

    cost, missing = submission_cost(
        sub,
        make_base(),
        months=3,
    )

    expected = (
        1000.0 * 0.05 * 3
        + 2000.0 * 0.01 * 3
    )

    assert abs(cost - expected) < 1e-9
    assert missing == 0


def test_missing_base_has_zero_cost():
    sub = pd.DataFrame({
        "user_id": [999],
        "category_id": [10],
        "rate_pct": [5],
    })

    cost, missing = submission_cost(
        sub,
        make_base(),
        months=3,
    )

    assert cost == 0
    assert missing == 1


def test_budget_overrun_is_detected():
    sub = pd.DataFrame({
        "user_id": [1],
        "category_id": [10],
        "rate_pct": [5],
    })

    errors = check_budget(
        sub,
        make_base(),
        budget=1.0,
        months=3,
    )

    assert errors


def test_valid_submission():
    users = make_users()
    categories = make_categories()

    sub = pd.DataFrame({
        "user_id": [1, 1, 2, 2],
        "category_id": [10, 20, 10, 20],
        "rate_pct": [5, 5, 5, 5],
    })

    assert validate_constraints(
        sub,
        users,
        categories,
        min_rows=1,
    ) == []


def test_segment_consistency_is_checked():
    users = pd.DataFrame({
        "user_id": [1, 2, 3],
        "segment": ["mass", "mass", "premium"],
    })

    categories = make_categories()

    sub = pd.DataFrame({
        "user_id": [1, 2, 3],
        "category_id": [10, 20, 10],
        "rate_pct": [5, 5, 5],
    })

    errors = validate_constraints(
        sub,
        users,
        categories,
        min_rows=1,
    )

    assert any("одного сегмента" in e for e in errors)


def test_category_rate_limit_is_checked():
    sub = pd.DataFrame({
        "user_id": [1],
        "category_id": [10],
        "rate_pct": [10],
    })

    errors = validate_constraints(
        sub,
        make_users(),
        make_categories(),
        min_rows=1,
    )

    assert any("r_max_pct" in e for e in errors)


def test_max_three_categories():
    sub = pd.DataFrame({
        "user_id": [1, 1, 1, 1],
        "category_id": [10, 20, 30, 40],
        "rate_pct": [1, 1, 1, 1],
    })

    categories = pd.DataFrame({
        "category_id": [10, 20, 30, 40],
        "eligible": [1, 1, 1, 1],
        "m_c": [0.4] * 4,
        "r_max_pct": [10] * 4,
    })

    errors = validate_constraints(
        sub,
        make_users(),
        categories,
        min_rows=1,
    )

    assert any("более чем 3" in e for e in errors)
