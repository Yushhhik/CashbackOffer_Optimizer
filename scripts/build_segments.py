
from pathlib import Path
import json

import pandas as pd

from sklearn.metrics import adjusted_rand_score

from src.segmentation import fit_segmentation


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUT = DATA / "segments"

CLUSTER_COUNTS = [3, 5, 8, 10]
MIN_SEGMENT_SIZE = 20
RANDOM_STATE = 42

MODELS = ["v2", "v3_c"]


def select_features(data, method):
    columns = [
        column
        for column in data.columns
        if column != "user_id"
    ]

    if method == "uplift_score":
        columns = [
            column
            for column in columns
            if column.startswith(
                "expected_score_category_"
            )
            or column in [
                "positive_score_share",
                "top3_score",
                "top3_profit",
                "top3_budget",
            ]
        ]

    columns = [
        column
        for column in columns
        if data[column].nunique() > 1
    ]

    return columns


def run_experiment(
    data,
    name,
    method,
    model,
    period,
    n_clusters,
    results,
):
    feature_columns = select_features(
        data,
        method,
    )

    print("\nEXPERIMENT:", name)
    print("Features:", len(feature_columns))

    try:
        segments, metadata = fit_segmentation(
            user_features=data,
            n_clusters=n_clusters,
            random_state=RANDOM_STATE,
            min_segment_size=MIN_SEGMENT_SIZE,
            feature_columns=feature_columns,
        )

    except ValueError as error:
        print("SKIPPED:", error)

        results.append({
            "experiment": name,
            "method": method,
            "model": model,
            "period": period,
            "n_clusters": n_clusters,
            "n_features": len(feature_columns),
            "status": "skipped",
            "error": str(error),
        })

        return

    assert len(segments) == len(data)

    assert not segments[
        "user_id"
    ].duplicated().any()

    assert segments[
        "segment_id"
    ].nunique() == n_clusters

    assert set(segments["user_id"]) == set(
        data["user_id"]
    )

    sizes = segments[
        "segment_id"
    ].value_counts()

    segments["segment"] = (
        "cluster_"
        + segments["segment_id"].astype(str)
    )

    segments.to_parquet(
        OUTPUT / f"{name}.parquet",
        index=False,
    )

    with open(
        OUTPUT / f"{name}.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
        )

    results.append({
        "experiment": name,
        "method": method,
        "model": model,
        "period": period,
        "n_clusters": n_clusters,
        "n_features": len(feature_columns),
        "silhouette_score": metadata[
            "silhouette_score"
        ],
        "min_size": int(sizes.min()),
        "max_size": int(sizes.max()),
        "size_ratio": float(
            sizes.max() / sizes.min()
        ),
        "status": "success",
    })

    print(
        "Silhouette:",
        round(metadata["silhouette_score"], 4),
    )

    print(
        "Sizes:",
        sizes.sort_index().to_dict(),
    )


def evaluate_stability():
    results = []

    for model in MODELS:
        for method in [
            "uplift_full",
            "uplift_score",
        ]:
            for k in CLUSTER_COUNTS:
                q3_path = OUTPUT / (
                    f"{method}_{model}_q3_k{k}.parquet"
                )

                q4_path = OUTPUT / (
                    f"{method}_{model}_q4_k{k}.parquet"
                )

                if (
                    not q3_path.exists()
                    or not q4_path.exists()
                ):
                    continue

                q3 = pd.read_parquet(q3_path)

                q4 = pd.read_parquet(q4_path)

                matched = q3.merge(
                    q4,
                    on="user_id",
                    suffixes=("_q3", "_q4"),
                    validate="one_to_one",
                )

                ari = adjusted_rand_score(
                    matched["segment_id_q3"],
                    matched["segment_id_q4"],
                )

                results.append({
                    "model": model,
                    "method": method,
                    "n_clusters": k,
                    "adjusted_rand_index": ari,
                })

    stability = pd.DataFrame(
        results,
        columns=[
            "model",
            "method",
            "n_clusters",
            "adjusted_rand_index",
        ],
    )

    stability.to_parquet(
        DATA / "segmentation_stability.parquet",
        index=False,
    )

    print("\nSEGMENTATION STABILITY")
    print(
        stability.round(4).to_string(
            index=False
        )
    )


def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    behavioral = pd.read_parquet(
        DATA / "segmentation_behavioral.parquet"
    )

    for k in CLUSTER_COUNTS:
        run_experiment(
            data=behavioral,
            name=f"behavioral_k{k}",
            method="behavioral",
            model="none",
            period="all",
            n_clusters=k,
            results=results,
        )

    for model in MODELS:
        for period in ["q3", "q4"]:
            data = pd.read_parquet(
                DATA / (
                    f"segmentation_uplift_"
                    f"{model}_{period}.parquet"
                )
            )

            for method in [
                "uplift_full",
                "uplift_score",
            ]:
                for k in CLUSTER_COUNTS:
                    run_experiment(
                        data=data,
                        name=(
                            f"{method}_{model}_"
                            f"{period}_k{k}"
                        ),
                        method=method,
                        model=model,
                        period=period,
                        n_clusters=k,
                        results=results,
                    )

    comparison = pd.DataFrame(results)

    comparison.to_parquet(
        DATA / "segmentation_comparison.parquet",
        index=False,
    )

    comparison.to_csv(
        DATA / "segmentation_comparison.csv",
        index=False,
    )

    successful = comparison.loc[
        comparison["status"] == "success"
    ]

    skipped = comparison.loc[
        comparison["status"] == "skipped"
    ]

    print("\nSUCCESSFUL EXPERIMENTS")
    print(
        successful.round(4).to_string(
            index=False
        )
    )

    print("\nTOTAL:", len(comparison))
    print("SUCCESSFUL:", len(successful))
    print("SKIPPED:", len(skipped))

    if not skipped.empty:
        print("\nSKIPPED EXPERIMENTS")

        print(
            skipped[
                ["experiment", "error"]
            ].to_string(index=False)
        )

    evaluate_stability()

    print("\nSEGMENTATION COMPLETED")


if __name__ == "__main__":
    main()
