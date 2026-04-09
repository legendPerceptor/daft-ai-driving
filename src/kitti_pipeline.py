"""End-to-end KITTI processing pipeline with Daft."""

import daft
import daft.functions as f
from daft import DataFrame
from pathlib import Path
from typing import Optional

from src.kitti_schema import KITTI_CLASSES, KITTI_FULL_SCHEMA, KITTI_CLASS_TO_ID
from src.kitti_dataset import download_kitti, get_kitti_structure, create_kitti_dataframe


def load_full_kitti(
    data_dir: str = "data/kitti",
    split: Optional[str] = None,
) -> DataFrame:
    """Load full KITTI dataset (train + val) into Daft DataFrame.

    Properly handles YOLO format where each label file contains multiple annotations.
    """
    paths = get_kitti_structure(data_dir)

    dataframes = []

    splits = [split] if split else ["train", "val"]

    for s in splits:
        label_dir = paths["root"] / "labels" / s
        image_dir = paths["root"] / "images" / s
        if not label_dir.exists():
            continue

        df = create_kitti_dataframe(label_dir, image_dir, s)

        # Add class name mapping using apply
        df = df.with_column(
            "class_name",
            df["class_id"].apply(lambda x: KITTI_CLASSES.get(x, "unknown"), return_dtype=daft.DataType.string()),
        )

        dataframes.append(df)

    if not dataframes:
        raise ValueError("No KITTI data found. Run download_kitti() first.")

    # Recursively concat all dataframes
    result = dataframes[0]
    for df in dataframes[1:]:
        result = result.concat(df)
    return result


def analyze_kitti(data_dir: str = "data/kitti") -> dict:
    """Run full analysis on KITTI dataset."""
    print("Loading KITTI dataset...")
    df = load_full_kitti(data_dir)
    total_rows = df.count_rows()
    print(f"Total annotations: {total_rows}")

    # Class distribution
    print("\n=== Class Distribution ===")
    class_dist = (
        df.groupby("class_id")
        .agg([f.count(daft.col("class_id")).alias("count")])
        .sort("class_id")
        .collect()
    )
    class_dist = class_dist.with_column(
        "class_name",
        class_dist["class_id"].apply(lambda x: KITTI_CLASSES.get(x, "unknown"), return_dtype=daft.DataType.string()),
    )
    print(class_dist.to_pandas())

    # BBox stats by class
    print("\n=== BBox Statistics by Class ===")
    bbox_stats = (
        df.groupby("class_id")
        .agg([
            f.count(daft.col("class_id")).alias("count"),
            daft.col("bbox_width").mean().alias("avg_width"),
            daft.col("bbox_height").mean().alias("avg_height"),
        ])
        .sort("class_id")
        .collect()
    )
    bbox_stats = bbox_stats.with_column(
        "class_name",
        bbox_stats["class_id"].apply(lambda x: KITTI_CLASSES.get(x, "unknown"), return_dtype=daft.DataType.string()),
    )
    print(bbox_stats.to_pandas())

    return {
        "total_annotations": total_rows,
        "class_distribution": class_dist.to_pandas(),
        "bbox_stats": bbox_stats.to_pandas(),
    }


def export_kitti_parquet(data_dir: str = "data/kitti", output_path: str = "data/kitti_processed.parquet") -> None:
    """Export KITTI dataset to Parquet for ML training."""
    df = load_full_kitti(data_dir)
    df.collect().write_parquet(output_path)
    print(f"Exported {df.count_rows().collect()} rows to {output_path}")


if __name__ == "__main__":
    # Download dataset
    print("Downloading KITTI dataset...")
    download_kitti()

    # Run analysis
    results = analyze_kitti()
    print("\n=== Analysis Complete ===")
