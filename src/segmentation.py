
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

log = logging.getLogger(__name__)


DEFAULT_FEATURES = [
    "monthly_spend_total",
    "monthly_spend_categories",
    "active_months",
    "avg_transaction",
    "spend_volatility",
    "online_share",
    "cashback_response",
]


def prepare_features(
    users: pd.DataFrame,
    feature_columns: list[str] | None = None
) -> tuple[pd.DataFrame, list[str]]:

    if feature_columns is None:
        feature_columns = DEFAULT_FEATURES

    missing = [
        col for col in feature_columns
        if col not in users.columns
    ]

    if missing:
        raise ValueError(
            f"Нет признаков для сегментации: {missing}"
        )

    X = users[feature_columns].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    return X, feature_columns


def fit_segmentation(
    user_features: pd.DataFrame,
    n_clusters: int = 5,
    random_state: int = 42,
    min_segment_size: int = 20,
    feature_columns: list[str] | None = None
) -> tuple[pd.DataFrame, dict]:

    if n_clusters < 2:
        raise ValueError(
            "Количество кластеров должно быть не менее 2"
        )

    if len(user_features) < n_clusters:
        raise ValueError(
            "Недостаточно клиентов для сегментации"
        )

    if user_features["user_id"].duplicated().any():
        raise ValueError(
            "В user_features должен быть один ряд на клиента"
        )

    X, feature_columns = prepare_features(
        user_features,
        feature_columns
    )

    imputer = SimpleImputer(
        strategy="median"
    )

    X_imputed = imputer.fit_transform(X)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_imputed
    )

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=20
    )

    labels = model.fit_predict(
        X_scaled
    )

    result = user_features[
        ["user_id"]
    ].copy()

    result["segment_id"] = labels

    sizes = result[
        "segment_id"
    ].value_counts()

    if (sizes < min_segment_size).any():
        raise ValueError(
            "Есть слишком маленькие сегменты: "
            f"{sizes.to_dict()}. "
            "Измените число кластеров или признаки."
        )

    if n_clusters < len(user_features):
        silhouette = silhouette_score(
            X_scaled,
            labels
        )
    else:
        silhouette = None

    summary = (
        user_features
        .merge(result, on="user_id")
        .groupby("segment_id")[feature_columns]
        .mean()
        .reset_index()
    )

    metadata = {
        "method": "KMeans",
        "n_clusters": n_clusters,
        "random_state": random_state,
        "silhouette_score": (
            float(silhouette)
            if silhouette is not None
            else None
        ),
        "segment_sizes": {
            str(k): int(v)
            for k, v in sizes.items()
        },
        "features": feature_columns,
        "summary": summary.to_dict(
            orient="records"
        )
    }

    log.info(
        "Сегментация завершена: %s кластеров",
        n_clusters
    )

    return result, metadata
