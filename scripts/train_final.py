import numpy as np
import pandas as pd

from src.io_utils import PROCESSED_DATA_DIR
from src.uplift import SLearnerV2, predict_uplift


def main():
    training = pd.read_parquet(
        PROCESSED_DATA_DIR / "training_data_extended.parquet"
    )

    prediction_data = pd.read_parquet(
        PROCESSED_DATA_DIR / "prediction_data_extended.parquet"
    )

    print("Обучение итоговой модели S-Learner V2")

    model = SLearnerV2()
    model.fit(training)

    uplift = predict_uplift(model, prediction_data)

    keys = ["user_id", "category_id", "rate_pct"]

    assert not uplift.duplicated(keys).any()
    assert not uplift.isna().any().any()

    assert np.isfinite(
        uplift.select_dtypes(include="number").to_numpy()
    ).all()

    assert (uplift["pred_spend_without_offer"] >= 0).all()

    assert (
        uplift["pred_spend_without_offer"]
        + uplift["cate_pred"] >= -1e-8
    ).all()

    expected_keys = prediction_data[keys].drop_duplicates()

    comparison = expected_keys.merge(
        uplift[keys],
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert comparison["_merge"].eq("both").all()

    output = PROCESSED_DATA_DIR / "uplift_final.parquet"

    uplift.to_parquet(output, index=False)

    print("Размер итогового прогноза:", uplift.shape)
    print("Файл сохранён:", output)
    print("Обучение успешно завершено")


if __name__ == "__main__":
    main()