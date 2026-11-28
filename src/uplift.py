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



class TLearner:
    def __init__(self):
        self.models = {}
        self.features = [
            column for column in FEATURE_COLUMNS
            if column != "rate_pct"
        ]

    def fit(self, df):
        self.models = {}

        for rate in sorted(df["rate_pct"].unique()):
            subset = df.loc[df["rate_pct"] == rate]

            if rate == 0:
                model = LGBMRegressor(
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
            else:
                model = LGBMRegressor(
                    objective="regression",
                    n_estimators=200,
                    learning_rate=0.03,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=40,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.85,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=42,
                    n_jobs=4,
                    verbosity=-1,
                )

            model.fit(
                subset[self.features],
                subset["target_spend"],
                categorical_feature=["category_id"]
            )

            self.models[int(rate)] = model

            print(
                f"T-Learner: ставка {rate}%, "
                f"обучено на {len(subset):,} строках"
            )

        return self

    def predict(self, df):
        predictions = np.zeros(len(df))

        for rate in df["rate_pct"].unique():
            if int(rate) not in self.models:
                raise ValueError(
                    f"Нет модели для ставки {rate}%"
                )

            mask = df["rate_pct"].eq(rate).to_numpy()

            predictions[mask] = self.models[int(rate)].predict(
                df.loc[mask, self.features]
            )

        return np.maximum(predictions, 0)



class ResidualLearner:
    def __init__(self):
        self.control_features = [
            column for column in FEATURE_COLUMNS
            if column != "rate_pct"
        ]

        self.control_model = LGBMRegressor(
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

        self.effect_model = LGBMRegressor(
            objective="regression",
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=50,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )

    def fit(self, df):
        control = df.loc[
            df["rate_pct"] == 0
        ].copy()

        treated = df.loc[
            df["rate_pct"] > 0
        ].copy()

        self.control_model.fit(
            control[self.control_features],
            control["target_spend"],
            categorical_feature=["category_id"]
        )

        control_predictions = np.maximum(
            self.control_model.predict(
                treated[self.control_features]
            ),
            0
        )

        treated["effect_target"] = (
            treated["target_spend"]
            - control_predictions
        )

        self.effect_model.fit(
            treated[FEATURE_COLUMNS],
            treated["effect_target"],
            categorical_feature=["category_id"]
        )

        return self

    def predict(self, df):
        predictions = np.maximum(
            self.control_model.predict(
                df[self.control_features]
            ),
            0
        )

        mask = df["rate_pct"].gt(0).to_numpy()

        if mask.any():
            effect = self.effect_model.predict(
                df.loc[mask, FEATURE_COLUMNS]
            )

            predictions[mask] += effect

        return np.maximum(predictions, 0)



class XLearner:
    def __init__(self):
        self.features = [
            column for column in FEATURE_COLUMNS
            if column != "rate_pct"
        ]

        self.control_model = None
        self.effect_models_control = {}
        self.effect_models_treated = {}
        self.category_weights = {}
        self.default_weights = {}

    def make_model(self, large_group=False):
        return LGBMRegressor(
            objective="regression",
            n_estimators=350 if large_group else 200,
            learning_rate=0.05 if large_group else 0.03,
            num_leaves=31 if large_group else 15,
            max_depth=7 if large_group else 4,
            min_child_samples=100 if large_group else 40,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.1 if large_group else 1.0,
            reg_lambda=1.0 if large_group else 5.0,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )

    def fit(self, df):
        from src.io_utils import load_categories

        self.effect_models_control = {}
        self.effect_models_treated = {}
        self.category_weights = {}
        self.default_weights = {}

        categories = load_categories()

        control = df.loc[df["rate_pct"] == 0].copy()

        self.control_model = self.make_model(
            large_group=True
        )

        self.control_model.fit(
            control[self.features],
            control["target_spend"],
            categorical_feature=["category_id"]
        )

        rates = sorted(
            df.loc[df["rate_pct"] > 0, "rate_pct"].unique()
        )

        for rate in rates:
            rate = int(rate)

            eligible_ids = categories.loc[
                categories["eligible"].eq(1)
                & categories["r_max_pct"].ge(rate),
                "category_id"
            ]

            control_subset = control.loc[
                control["category_id"].isin(eligible_ids)
            ].copy()

            treated = df.loc[
                df["rate_pct"].eq(rate)
                & df["category_id"].isin(eligible_ids)
            ].copy()

            if control_subset.empty or treated.empty:
                raise ValueError(
                    f"Недостаточно данных для ставки {rate}%"
                )

            treated_model = self.make_model()

            treated_model.fit(
                treated[self.features],
                treated["target_spend"],
                categorical_feature=["category_id"]
            )

            predicted_control = np.maximum(
                self.control_model.predict(
                    treated[self.features]
                ),
                0
            )

            predicted_treated = np.maximum(
                treated_model.predict(
                    control_subset[self.features]
                ),
                0
            )

            treated_effect = (
                treated["target_spend"].to_numpy()
                - predicted_control
            )

            control_effect = (
                predicted_treated
                - control_subset["target_spend"].to_numpy()
            )

            effect_model_treated = self.make_model()

            effect_model_treated.fit(
                treated[self.features],
                treated_effect,
                categorical_feature=["category_id"]
            )

            effect_model_control = self.make_model(
                large_group=True
            )

            effect_model_control.fit(
                control_subset[self.features],
                control_effect,
                categorical_feature=["category_id"]
            )

            control_counts = (
                control_subset.groupby("category_id").size()
            )

            treated_counts = (
                treated.groupby("category_id")
                .size()
                .reindex(control_counts.index, fill_value=0)
            )

            weights = (
                (treated_counts + 1)
                / (treated_counts + control_counts + 2)
            )

            self.effect_models_control[rate] = (
                effect_model_control
            )

            self.effect_models_treated[rate] = (
                effect_model_treated
            )

            self.category_weights[rate] = weights

            self.default_weights[rate] = (
                len(treated)
                / (len(treated) + len(control_subset))
            )

            print(
                f"X-Learner: ставка {rate}%, "
                f"control={len(control_subset):,}, "
                f"treated={len(treated):,}, "
                f"weight={self.default_weights[rate]:.4f}"
            )

        return self

    def predict(self, df):
        predictions = np.maximum(
            self.control_model.predict(
                df[self.features]
            ),
            0
        )

        for rate in df["rate_pct"].unique():
            rate = int(rate)

            if rate == 0:
                continue

            if rate not in self.effect_models_treated:
                raise ValueError(
                    f"Нет X-Learner для ставки {rate}%"
                )

            mask = df["rate_pct"].eq(rate).to_numpy()

            subset = df.loc[mask]

            effect_control = (
                self.effect_models_control[rate]
                .predict(subset[self.features])
            )

            effect_treated = (
                self.effect_models_treated[rate]
                .predict(subset[self.features])
            )

            weights = (
                subset["category_id"]
                .map(self.category_weights[rate])
                .fillna(self.default_weights[rate])
                .to_numpy()
            )

            effect = (
                weights * effect_control
                + (1 - weights) * effect_treated
            )

            predictions[mask] += effect

        return np.maximum(predictions, 0)



class SLearnerV2(SLearner):
    def __init__(self):
        super().__init__()

        from src.recent_features import RECENT_FEATURE_COLUMNS

        self.features = (
            FEATURE_COLUMNS + RECENT_FEATURE_COLUMNS
        )

    def fit(self, df):
        self.model.fit(
            df[self.features],
            df["target_spend"],
            categorical_feature=["category_id"]
        )

        return self

    def predict(self, df):
        predictions = self.model.predict(
            df[self.features]
        )

        return np.maximum(predictions, 0)

    def feature_importance(self):
        return pd.DataFrame({
            "feature": self.features,
            "importance": self.model.booster_
            .feature_importance(importance_type="gain")
        }).sort_values(
            "importance",
            ascending=False
        )


class CatBoostSLearner:
    def __init__(self):
        from catboost import CatBoostRegressor
        from src.recent_features import RECENT_FEATURE_COLUMNS

        self.features = (
            FEATURE_COLUMNS + RECENT_FEATURE_COLUMNS
        )

        self.model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=500,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5,
            random_seed=42,
            thread_count=4,
            verbose=False,
            allow_writing_files=False
        )

    def fit(self, df):
        self.model.fit(
            df[self.features],
            df["target_spend"],
            cat_features=["category_id"]
        )

        return self

    def predict(self, df):
        predictions = self.model.predict(
            df[self.features]
        )

        return np.maximum(predictions, 0)

    def feature_importance(self):
        return pd.DataFrame({
            "feature": self.features,
            "importance": self.model.get_feature_importance()
        }).sort_values(
            "importance",
            ascending=False
        )


from src.recent_features import (
    RECENT_FEATURE_COLUMNS,
)

from src.behavioral_features import (
    BEHAVIORAL_FEATURE_COLUMNS,
)

from src.response_features import (
    RESPONSE_FEATURE_COLUMNS,
)

from src.seasonal_features import (
    SEASONAL_FEATURE_COLUMNS,
)


class SLearnerV3(SLearnerV2):
    def __init__(self):
        super().__init__()

        self.features = (
            FEATURE_COLUMNS
            + RECENT_FEATURE_COLUMNS
            + BEHAVIORAL_FEATURE_COLUMNS
            + RESPONSE_FEATURE_COLUMNS
            + SEASONAL_FEATURE_COLUMNS
        )

        self.features = [
            column
            for column in self.features
            if column != "is_december"
        ]


class CustomSLearner(SLearnerV2):
    def __init__(self, extra_features=None):
        super().__init__()

        self.features = (
            FEATURE_COLUMNS
            + RECENT_FEATURE_COLUMNS
            + list(extra_features or [])
        )

        self.features = list(
            dict.fromkeys(self.features)
        )

        self.features = [
            column
            for column in self.features
            if column != "is_december"
        ]

