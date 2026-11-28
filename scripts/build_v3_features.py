
from pathlib import Path

import numpy as np
import pandas as pd

from src.uplift import FEATURE_COLUMNS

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
    build_seasonal_features,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

KEYS = ["user_id", "category_id"]

V3_FEATURE_COLUMNS = (
    FEATURE_COLUMNS
    + RECENT_FEATURE_COLUMNS
    + BEHAVIORAL_FEATURE_COLUMNS
    + RESPONSE_FEATURE_COLUMNS
    + SEASONAL_FEATURE_COLUMNS
)


def attach_v3_features(
    data,
    behavioral,
    response,
    seasonal,
):
    result = data.copy()

    result = result.merge(
        behavioral,
        on=KEYS,
        how="left",
        validate="many_to_one",
    )

    result = result.merge(
        response,
        on=KEYS + ["snapshot_month"],
        how="left",
        validate="many_to_one",
    )

    result = result.merge(
        seasonal,
        on=KEYS + ["month_num"],
        how="left",
        validate="many_to_one",
    )

    values = result["historical_relative_response"]

    result["historical_relative_response"] = (
        np.sign(values) * np.log1p(np.abs(values))
    )

    assert len(result) == len(data)

    assert len(V3_FEATURE_COLUMNS) == len(
        set(V3_FEATURE_COLUMNS)
    )

    missing_columns = [
        column for column in V3_FEATURE_COLUMNS
        if column not in result.columns
    ]

    assert not missing_columns, missing_columns

    assert not result[
        V3_FEATURE_COLUMNS
    ].isna().any().any()

    assert np.isfinite(
        result[
            V3_FEATURE_COLUMNS
        ].to_numpy(dtype=float)
    ).all()

    return result


def main():
    print("1. LOADING DATA")

    training = pd.read_parquet(
        DATA / "training_data_extended.parquet"
    )

    prediction = pd.read_parquet(
        DATA / "prediction_data_extended.parquet"
    )

    behavioral = pd.read_parquet(
        DATA / "behavioral_features.parquet"
    )

    response = pd.read_parquet(
        DATA / "response_features.parquet"
    )

    monthly_spend = pd.read_parquet(
        DATA / "monthly_spend.parquet"
    )

    print("Training:", training.shape)
    print("Prediction:", prediction.shape)
    print("Behavioral:", behavioral.shape)
    print("Response:", response.shape)

    print("\n2. BUILDING SEASONAL FEATURES")

    seasonal = build_seasonal_features(
        monthly_spend
    )

    assert not seasonal.duplicated(
        KEYS + ["month_num"]
    ).any()

    assert not seasonal.isna().any().any()

    assert np.isfinite(
        seasonal[
            SEASONAL_FEATURE_COLUMNS
        ].to_numpy(dtype=float)
    ).all()

    print("Seasonal:", seasonal.shape)

    seasonal.to_parquet(
        DATA / "seasonal_features.parquet",
        index=False,
    )

    print("\n3. BUILDING V3 TRAINING DATA")

    training_v3 = attach_v3_features(
        training,
        behavioral,
        response,
        seasonal,
    )

    assert not training_v3.duplicated(
        KEYS + ["month"]
    ).any()

    assert training_v3["target_spend"].notna().all()

    print("Training V3:", training_v3.shape)

    print("\n4. BUILDING V3 PREDICTION DATA")

    prediction_v3 = attach_v3_features(
        prediction,
        behavioral,
        response,
        seasonal,
    )

    assert not prediction_v3.duplicated(
        KEYS + ["month", "rate_pct"]
    ).any()

    print("Prediction V3:", prediction_v3.shape)

    print("\n5. FEATURE DIAGNOSTICS")

    diagnostics = pd.DataFrame({
        "unique_train": training_v3[
            V3_FEATURE_COLUMNS
        ].nunique(),
        "unique_prediction": prediction_v3[
            V3_FEATURE_COLUMNS
        ].nunique(),
        "missing_train": training_v3[
            V3_FEATURE_COLUMNS
        ].isna().sum(),
        "zero_pct_train": (
            training_v3[
                V3_FEATURE_COLUMNS
            ].eq(0).mean() * 100
        ),
    })

    print(
        diagnostics.round(3).to_string()
    )

    print("\nConstant training features:")

    print(
        diagnostics.loc[
            diagnostics["unique_train"] <= 1
        ].index.tolist()
    )

    print("\n6. SAVING DATA")

    training_v3.to_parquet(
        DATA / "training_data_v3.parquet",
        index=False,
    )

    prediction_v3.to_parquet(
        DATA / "prediction_data_v3.parquet",
        index=False,
    )

    print("\nTotal V3 features:", len(V3_FEATURE_COLUMNS))

    print(
        "Training months:",
        sorted(training_v3["month"].unique()),
    )

    print(
        "Prediction months:",
        sorted(prediction_v3["month"].unique()),
    )

    print("\nV3 DATA IS READY")


if __name__ == "__main__":
    main()
