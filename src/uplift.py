import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURE_COLUMNS = [
    "category_id",
    "rate_pct",
    "total_spend_2024",
    "avg_monthly_spend_2024",
    "std_monthly_spend_2024",
    "max_monthly_spend_2024",
    "total_purchases_2024",
    "avg_monthly_purchases_2024",
    "active_months_2024",
    "total_refunds_2024",
    "avg_purchase_rub_2024",
    "spend_volatility_2024",
    "spend_q1_2024",
    "spend_q2_2024",
    "spend_q3_2024",
    "spend_q4_2024",
    "share_q1_2024",
    "share_q2_2024",
    "share_q3_2024",
    "share_q4_2024",
    "age_2024",
    "client_tenure_2024",
    "num_cards_2024",
    "num_credit_cards_2024",
    "num_debit_cards_2024",
    "month_num",
    "same_month_spend_2024",
]


class BaselineModel:
    def __init__(self):
        self.adjustments = None
        self.control_adjustments = None

    def historical_prediction(self, df):
        return (
            0.5 * df["avg_monthly_spend_2024"]
            + 0.5 * df["same_month_spend_2024"]
        )

    def fit(self, df):
        data = df.copy()

        data["residual"] = (
            data["target_spend"]
            - self.historical_prediction(data)
        )

        controls = data.loc[data["rate_pct"] == 0]

        self.control_adjustments = (
            controls.groupby("category_id")["residual"]
            .mean()
            .rename("control_adjustment")
            .reset_index()
        )

        stats = (
            data.groupby(["category_id", "rate_pct"])
            ["residual"]
            .agg(["mean", "count"])
            .reset_index()
        )

        stats = stats.merge(
            self.control_adjustments,
            on="category_id",
            how="left"
        )

        stats["control_adjustment"] = (
            stats["control_adjustment"].fillna(0)
        )

        weight = stats["count"] / (stats["count"] + 30)

        stats["adjustment"] = (
            weight * stats["mean"]
            + (1 - weight) * stats["control_adjustment"]
        )

        self.adjustments = stats[
            ["category_id", "rate_pct", "adjustment"]
        ]

        return self

    def predict(self, df):
        data = df.merge(
            self.adjustments,
            on=["category_id", "rate_pct"],
            how="left"
        )

        data = data.merge(
            self.control_adjustments,
            on="category_id",
            how="left"
        )

        adjustment = (
            data["adjustment"]
            .fillna(data["control_adjustment"])
            .fillna(0)
        )

        predictions = (
            self.historical_prediction(data)
            + adjustment
        )

        return np.maximum(predictions.to_numpy(), 0)


class SLearner:
    def __init__(self):
        self.model = LGBMRegressor(
            objective="regression",
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=7,
            min_child_samples=100,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )

    def fit(self, df):
        self.model.fit(
            df[FEATURE_COLUMNS],
            df["target_spend"],
            categorical_feature=["category_id"]
        )

        return self

    def predict(self, df):
        predictions = self.model.predict(
            df[FEATURE_COLUMNS]
        )

        return np.maximum(predictions, 0)

    def feature_importance(self):
        return pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance": self.model.booster_.feature_importance(
                importance_type="gain"
            ),
        }).sort_values(
            "importance",
            ascending=False
        )


def evaluate_model(model, df, model_name):
    predictions = model.predict(df)

    results = []

    groups = {
        "all": np.ones(len(df), dtype=bool),
        "without_offer": df["rate_pct"].eq(0).to_numpy(),
        "with_offer": df["rate_pct"].gt(0).to_numpy(),
    }

    for rate in [1, 2, 3, 5, 7, 10]:
        groups[f"rate_{rate}"] = (
            df["rate_pct"].eq(rate).to_numpy()
        )

    actual = df["target_spend"].to_numpy()

    for group_name, mask in groups.items():
        if mask.sum() == 0:
            continue

        results.append({
            "model": model_name,
            "group": group_name,
            "rows": int(mask.sum()),
            "mae": mean_absolute_error(
                actual[mask],
                predictions[mask]
            ),
            "rmse": np.sqrt(
                mean_squared_error(
                    actual[mask],
                    predictions[mask]
                )
            ),
        })

    return pd.DataFrame(results)


def build_prediction_data(
    category_features,
    user_features,
    monthly_spend,
    categories,
    rules
):
    eligible = categories.loc[
        categories["eligible"] == 1,
        ["category_id", "m_c", "r_max_pct"]
    ].copy()

    data = category_features.merge(
        eligible,
        on="category_id",
        how="inner",
        validate="many_to_one"
    )

    data = data.merge(
        user_features,
        on="user_id",
        how="left",
        validate="many_to_one"
    )

    months = pd.DataFrame({
        "month": [
            "2025-10",
            "2025-11",
            "2025-12",
        ],
        "month_num": [10, 11, 12],
    })

    data = data.merge(
        months,
        how="cross"
    )

    previous_year = monthly_spend.loc[
        monthly_spend["month"].str.startswith("2024"),
        ["user_id", "category_id", "month", "spend_rub"]
    ].copy()

    previous_year["month_num"] = (
        previous_year["month"].str[-2:].astype(int)
    )

    previous_year = previous_year.drop(
        columns="month"
    ).rename(
        columns={
            "spend_rub": "same_month_spend_2024"
        }
    )

    data = data.merge(
        previous_year,
        on=["user_id", "category_id", "month_num"],
        how="left",
        validate="many_to_one"
    )

    data["same_month_spend_2024"] = (
        data["same_month_spend_2024"].fillna(0)
    )

    rates = pd.DataFrame({
        "rate_pct": rules["rate_grid_pct"]
    })

    data = data.merge(
        rates,
        how="cross"
    )

    data = data.loc[
        data["rate_pct"] <= data["r_max_pct"]
    ].reset_index(drop=True)

    return data


def predict_uplift(model, prediction_data):
    data = prediction_data.copy()

    data["pred_spend_with_offer"] = model.predict(data)

    control = data.drop_duplicates(
        ["user_id", "category_id", "month"]
    ).copy()

    control["rate_pct"] = 0

    control["pred_spend_without_offer"] = (
        model.predict(control)
    )

    data = data.merge(
        control[
            [
                "user_id",
                "category_id",
                "month",
                "pred_spend_without_offer",
            ]
        ],
        on=["user_id", "category_id", "month"],
        how="left",
        validate="many_to_one"
    )

    data["cate_pred"] = (
        data["pred_spend_with_offer"]
        - data["pred_spend_without_offer"]
    )

    result = (
        data.groupby(
            ["user_id", "category_id", "rate_pct"],
            as_index=False
        )
        .agg(
            cate_pred=("cate_pred", "mean"),
            pred_spend_without_offer=(
                "pred_spend_without_offer",
                "mean"
            ),
            m_c=("m_c", "first"),
        )
    )

    return result
