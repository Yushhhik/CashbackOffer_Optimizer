import argparse
import json

import pandas as pd

from src.config import Config
from src.segmentation import fit_segmentation
from src.segmentation_features import (
    build_uplift_segmentation_features,
)
from scripts.build_segments import select_features


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--strategy",
        required=True
    )

    args = parser.parse_args()

    cfg = Config.from_file()
    processed = cfg.processed_dir()

    strategy = args.strategy
    prefix = f"pipeline.strategies.{strategy}"

    method = cfg.require(
        f"{prefix}.segmentation"
    )

    bank = pd.read_parquet(
        processed / "eligibility.parquet"
    )

    metadata = {
        "strategy": strategy,
        "method": method,
    }

    if method == "bank":
        segments = bank[
            ["user_id", "segment"]
        ].copy()

    elif method == "uplift_score":
        uplift = pd.read_parquet(
            processed
            / cfg.require("pipeline.model_file")
        )

        base = pd.read_parquet(
            processed / "monthly_base.parquet"
        )

        features = build_uplift_segmentation_features(
            uplift=uplift,
            monthly_base=base,
            cashback_weight=float(
                cfg.require("pipeline.score_weight")
            ),
        )

        columns = select_features(
            features,
            method
        )

        segments, cluster_metadata = fit_segmentation(
            user_features=features,
            n_clusters=int(
                cfg.require(f"{prefix}.n_clusters")
            ),
            random_state=int(
                cfg.require("pipeline.random_state")
            ),
            min_segment_size=int(
                cfg.require("pipeline.min_segment_size")
            ),
            feature_columns=columns,
        )

        segments["segment"] = (
            "cluster_"
            + segments["segment_id"].astype(str)
        )

        metadata.update(cluster_metadata)

    else:
        raise ValueError(
            f"Неизвестный метод сегментации: {method}"
        )

    assert not segments["user_id"].duplicated().any()
    assert not segments["segment"].isna().any()

    assert set(segments["user_id"]) == set(
        bank["user_id"]
    )

    segments = segments.sort_values(
        "user_id"
    ).reset_index(drop=True)

    sizes = segments["segment"].value_counts()

    metadata["segment_sizes"] = {
        str(k): int(v)
        for k, v in sizes.items()
    }

    metadata["n_clusters"] = int(
        segments["segment"].nunique()
    )

    output = processed / "final_segments"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    segments.to_parquet(
        output / f"{strategy}.parquet",
        index=False
    )

    (output / f"{strategy}.json").write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nИТОГОВАЯ СЕГМЕНТАЦИЯ")
    print("Стратегия:", strategy)
    print("Метод:", method)
    print("Клиентов:", len(segments))
    print("Сегментов:", segments["segment"].nunique())

    print("\nРазмеры сегментов:")
    print(sizes.sort_index().to_string())

    print("\nСегментация успешно завершена")


if __name__ == "__main__":
    main()