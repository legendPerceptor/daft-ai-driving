#!/usr/bin/env python3
"""Example: Daft for KITTI Dataset Processing.

Usage:
    # Download dataset
    python example.py --download

    # Run full analysis
    python example.py --analyze

    # Export to Parquet
    python example.py --export
"""

import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.kitti_dataset import download_kitti, get_kitti_structure
from src.kitti_pipeline import load_full_kitti, analyze_kitti, export_kitti_parquet
from src.kitti_eda import load_yolo_labels, class_distribution, bbox_statistics
from src.kitti_analytics import filter_by_size, filter_by_class, create_size_categories


def main():
    parser = argparse.ArgumentParser(description="Daft for KITTI Dataset Processing")
    parser.add_argument("--download", action="store_true", help="Download KITTI dataset")
    parser.add_argument("--analyze", action="store_true", help="Run full analysis")
    parser.add_argument("--export", action="store_true", help="Export to Parquet")
    parser.add_argument("--data-dir", default="data/kitti", help="Data directory")
    args = parser.parse_args()

    if args.download:
        print("Downloading KITTI dataset...")
        path = download_kitti(args.data_dir)
        print(f"Downloaded to: {path}")
        paths = get_kitti_structure(args.data_dir)
        print(f"Structure: {paths}")

    if args.analyze:
        results = analyze_kitti(args.data_dir)
        print(f"\nTotal annotations: {results['total_annotations']}")

    if args.export:
        output = "data/kitti_processed.parquet"
        export_kitti_parquet(args.data_dir, output)
        print(f"Exported to: {output}")

    if not (args.download or args.analyze or args.export):
        parser.print_help()


if __name__ == "__main__":
    main()
