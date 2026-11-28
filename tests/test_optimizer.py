
import pandas as pd
import pytest

from src.optimizer import (
    build_candidates,
    expand_segment_offers,
    optimize,
)


def make_inputs():
    eligibility = pd.DataFrame({
        "user_id": [1, 2, 3, 4],
        "segment": ["mass", "mass", "premium", "premium"],
    })

    expected = pd.DataFrame({
        "user_id": [1, 2, 3, 4],
        "category_id": [10, 10, 10, 10],
        "expected_monthly_spend": [1000, 1200, 900, 1100],
    })

    base = pd.DataFrame({
        "user_id": [1, 2, 3, 4],
        "category_id": [10, 10, 10, 10],
        "monthly_base": [1000, 1200, 900, 1100],
    })

    categories = pd.DataFrame({
        "category_id": [10],
        "eligible": [1],
        "m_c": [0.5],
        "r_max_pct": [10],
    })

    response = pd.DataFrame({
        "category_id": [10],
        "elasticity": [0.9],
        "tau": [4.0],
        "n_users": [100],
        "observed_uplift": [0.5],
    })

    return expected, base, eligibility, categories, response


def test_candidates_are_segment_level():
    expected, base, eligibility, categories, response = make_inputs()

    candidates = build_candidates(
        expected,
        base,
        eligibility,
        categories,
        response,
    )

    assert set(candidates["segment"]) == {"mass", "premium"}
    assert candidates["category_id"].nunique() == 1
    assert len(candidates) == 2


def test_optimizer_respects_budget():
    expected, base, eligibility, categories, response = make_inputs()

    candidates = build_candidates(
        expected,
        base,
        eligibility,
        categories,
        response,
    )

    result = optimize(
        candidates,
        budget=1000,
        safety_margin=0,
    )

    assert result.spent <= 1000 + 1e-6
    assert result.expected_score > 0
    assert not result.segment_offers.duplicated(
        ["segment", "category_id"]
    ).any()


def test_expansion_gives_same_offer_to_segment():
    expected, base, eligibility, categories, response = make_inputs()

    candidates = build_candidates(
        expected,
        base,
        eligibility,
        categories,
        response,
    )

    result = optimize(
        candidates,
        budget=10000,
        safety_margin=0,
    )

    submission = expand_segment_offers(
        result.segment_offers,
        eligibility,
    )

    mass = submission[submission["user_id"].isin([1, 2])]
    premium = submission[submission["user_id"].isin([3, 4])]

    assert mass[["category_id", "rate_pct"]].drop_duplicates().shape[0] == 1
    assert premium[["category_id", "rate_pct"]].drop_duplicates().shape[0] == 1


def test_max_categories_per_segment():
    rows = []

    for category_id in range(1, 6):
        rows.append({
            "segment": "mass",
            "category_id": category_id,
            "expected_monthly_spend": 1000.0,
            "monthly_base": 100.0,
            "m_c": 0.5,
            "r_max_pct": 10,
            "elasticity": 0.9,
            "tau": 4.0,
        })

    candidates = pd.DataFrame(rows)

    result = optimize(
        candidates,
        budget=100000,
        max_categories=3,
        safety_margin=0,
    )

    assert len(result.segment_offers) <= 3


def test_no_profitable_candidates_raises():
    candidates = pd.DataFrame({
        "segment": ["mass"],
        "category_id": [10],
        "expected_monthly_spend": [100.0],
        "monthly_base": [10000.0],
        "m_c": [0.01],
        "r_max_pct": [1],
        "elasticity": [0.01],
        "tau": [100.0],
    })

    with pytest.raises(ValueError):
        optimize(
            candidates,
            budget=1000,
            safety_margin=0,
        )
