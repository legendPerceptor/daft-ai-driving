"""Advanced analytics for KITTI dataset using Daft."""

import daft
import daft.functions as f
from daft import DataFrame
from pathlib import Path


def filter_by_size(
    df: DataFrame,
    min_width: float = 0.0,
    min_height: float = 0.0,
    max_width: float = 1.0,
    max_height: float = 1.0,
) -> DataFrame:
    """Filter bounding boxes by size thresholds."""
    return df.filter(
        (daft.col("bbox_width") >= min_width)
        & (daft.col("bbox_height") >= min_height)
        & (daft.col("bbox_width") <= max_width)
        & (daft.col("bbox_height") <= max_height)
    )


def filter_by_class(df: DataFrame, class_names: list[str]) -> DataFrame:
    """Filter dataframe by class names."""
    from src.kitti_schema import KITTI_CLASS_TO_ID

    class_ids = [KITTI_CLASS_TO_ID[name] for name in class_names]
    return df.filter(daft.col("class_id").is_in(class_ids))


def create_size_categories(df: DataFrame) -> DataFrame:
    """Categorize objects by size (small/medium/large)."""
    area = daft.col("bbox_width") * daft.col("bbox_height")

    return df.with_column(
        "size_category",
        f.when(area < 0.01, daft.lit("small"))
        .when(area < 0.05, daft.lit("medium"))
        .otherwise(daft.lit("large")),
    )


def compute_area_stats(df: DataFrame) -> DataFrame:
    """Compute bounding box area statistics."""
    area = daft.col("bbox_width") * daft.col("bbox_height")
    return df.with_column("bbox_area", area).groupby("class_id").agg([
        f.avg(daft.col("bbox_area")).alias("avg_area"),
        f.stddev(daft.col("bbox_area")).alias("std_area"),
        f.min(daft.col("bbox_area")).alias("min_area"),
        f.max(daft.col("bbox_area")).alias("max_area"),
    ]).sort("class_id").collect()


def export_to_parquet(df: DataFrame, output_path: str) -> None:
    """Export Daft DataFrame to Parquet format."""
    df.collect().write_parquet(output_path)
    print(f"Exported to {output_path}")


def enrich_with_image_paths(df: DataFrame, image_dir: Path) -> DataFrame:
    """Enrich labels with full image paths.

    Note: This requires the label filename to match the image filename.
    """
    # Get label filename and derive image path
    # In KITTI YOLO format, label files are like 000001.txt -> images/000001.png
    return df.with_column(
        "image_path",
        daft.lit(str(image_dir)) + "/" + daft.col("filename").replace(".txt", ".png"),
    )
