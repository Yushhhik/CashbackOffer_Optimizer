
from __future__ import annotations

import pandas as pd


ALLOWED_RATES = (1, 2, 3, 5, 7, 10)
MAX_CATEGORIES_PER_USER = 3
MIN_SUBMISSION_ROWS = 300
SUBMISSION_COLUMNS = ["user_id", "category_id", "rate_pct"]
SUBMISSION_SEP = ";"


def validate_constraints(
    sub: pd.DataFrame,
    users: pd.DataFrame,
    categories: pd.DataFrame,
    rates=ALLOWED_RATES,
    max_categories: int = MAX_CATEGORIES_PER_USER,
    min_rows: int | None = MIN_SUBMISSION_ROWS,
) -> list[str]:

    errors = []

    if list(sub.columns) != SUBMISSION_COLUMNS:
        return [
            f"Колонки должны быть {SUBMISSION_COLUMNS}, "
            f"получено {list(sub.columns)}"
        ]

    if sub.empty:
        return ["Сабмит пустой"]

    if sub.isna().any().any():
        errors.append("В сабмите есть пропуски")

    if min_rows is not None and len(sub) < min_rows:
        errors.append(
            f"Строк {len(sub)}, требуется не менее {min_rows}"
        )

    if sub.duplicated(["user_id", "category_id"]).any():
        errors.append("Есть дубли user_id + category_id")

    if (sub.groupby("user_id").size() > max_categories).any():
        errors.append(
            f"Есть клиенты с более чем {max_categories} категориями"
        )

    numeric_rates = pd.to_numeric(
        sub["rate_pct"], errors="coerce"
    )

    if numeric_rates.isna().any():
        errors.append("Есть некорректные ставки")
    else:
        bad_rates = set(numeric_rates) - set(rates)

        if bad_rates:
            errors.append(
                f"Недопустимые ставки: {sorted(bad_rates)}"
            )

    known_users = set(users["user_id"])

    if not sub["user_id"].isin(known_users).all():
        errors.append("В сабмите есть неизвестные user_id")

    eligible_categories = categories[
        categories["eligible"] == 1
    ].copy()

    category_limits = eligible_categories.set_index(
        "category_id"
    )["r_max_pct"].to_dict()

    unknown = ~sub["category_id"].isin(category_limits)

    if unknown.any():
        errors.append(
            f"Неeligible или неизвестных категорий: {int(unknown.sum())}"
        )

    valid = sub[sub["category_id"].isin(category_limits)].copy()

    if not valid.empty:
        limits = valid["category_id"].map(category_limits)

        over = (
            pd.to_numeric(valid["rate_pct"], errors="coerce")
            > limits
        )

        if over.any():
            errors.append(
                f"Ставок выше r_max_pct: {int(over.sum())}"
            )

    if not errors and "segment" in users.columns:
        signatures = {uid: tuple(sorted(zip(g.category_id, g.rate_pct))) for uid, g in sub.groupby("user_id")}
        membership = users[["user_id", "segment"]].copy()
        membership["signature"] = membership.user_id.map(lambda uid: signatures.get(uid, ()))
        if membership.user_id.duplicated().any() or membership.segment.isna().any():
            errors.append("Некорректная сегментация")
        elif membership.groupby("segment")["signature"].nunique().gt(1).any():
            errors.append("Клиенты одного сегмента получили разные предложения")

    return errors
