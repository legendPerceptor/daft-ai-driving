"""Exploratory Data Analysis for KITTI dataset using Daft."""

from pathlib import Path
import daft
import daft.functions as f
from daft import DataFrame
from src.kitti_schema import KITTI_CLASSES
from src.kitti_dataset import create_kitti_dataframe


def load_yolo_labels(label_dir: Path, image_dir: Path, split: str = "train") -> DataFrame:
    """Load YOLO format labels into Daft DataFrame.

    YOLO format: <class_id> <x_center> <y_center> <width> <height>
    All values normalized to [0, 1]
    """
    return create_kitti_dataframe(label_dir, image_dir, split)


def class_distribution(df: DataFrame) -> dict:
    """Compute class distribution statistics."""
    class_counts = (
        df.groupby("class_id")
        .agg([f.count(daft.col("class_id")).alias("count")])
        .sort("class_id")
        .collect()
    )

    # Map class IDs to names using apply
    class_counts = class_counts.with_column(
        "class_name",
        class_counts["class_id"].apply(lambda x: KITTI_CLASSES.get(x, "unknown"), return_dtype=daft.DataType.string()),
    )
    return class_counts


def bbox_statistics(df: DataFrame) -> DataFrame:
    """Compute bounding box statistics per class."""
    return (
        df.groupby("class_id")
        .agg([
            f.count(daft.col("class_id")).alias("count"),
            f.avg(daft.col("bbox_width")).alias("avg_width"),
            f.avg(daft.col("bbox_height")).alias("avg_height"),
            f.stddev(daft.col("bbox_width")).alias("std_width"),
            f.stddev(daft.col("bbox_height")).alias("std_height"),
            f.avg(daft.col("bbox_width") / daft.col("bbox_height")).alias("avg_aspect_ratio"),
        ])
        .sort("class_id")
        .collect()
    )


def objects_per_image(df: DataFrame) -> DataFrame:
    """Compute statistics of objects per image."""
    # Group by filename since each image has multiple annotations
    return df.groupby("filename").agg([
        f.count(daft.col("class_id")).alias("num_objects"),
    ]).select(
        daft.col("num_objects").mean().alias("avg_objects"),
        daft.col("num_objects").max().alias("max_objects"),
        daft.col("num_objects").min().alias("min_objects"),
    ).collect()


def run_eda(data_dir: str = "data/kitti") -> None:
    """Run full EDA on KITTI dataset."""
    data_path = Path(data_dir)

    print("Loading KITTI YOLO labels...")
    train_labels = load_yolo_labels(
        data_path / "labels" / "train",
        data_path / "images" / "train",
        "train"
    )
    val_labels = load_yolo_labels(
        data_path / "labels" / "val",
        data_path / "images" / "val",
        "val"
    )

    # Combine train and val
    df = train_labels.concat(val_labels)
    print(f"Total annotations: {df.count_rows()}")

    print("\n=== Class Distribution ===")
    class_dist = class_distribution(df)
    print(class_dist.to_pandas())

    print("\n=== BBox Statistics by Class ===")
    bbox_stats = bbox_statistics(df)
    print(bbox_stats.to_pandas())

    print("\n=== Objects per Image ===")
    img_stats = objects_per_image(df)
    print(img_stats.to_pandas())
