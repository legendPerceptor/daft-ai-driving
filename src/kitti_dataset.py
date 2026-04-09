"""Download and organize KITTI dataset."""

import zipfile
import requests
import os
from pathlib import Path
from typing import Optional, Tuple, List
import daft


def parse_yolo_label_file(filepath: Path, filename: str, split: str) -> List[dict]:
    """Parse a single YOLO format label file.

    YOLO format: <class_id> <x_center> <y_center> <width> <height>
    Each line is one object annotation.
    """
    annotations = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    annotations.append({
                        "filename": filename,
                        "class_id": int(parts[0]),
                        "bbox_x_center": float(parts[1]),
                        "bbox_y_center": float(parts[2]),
                        "bbox_width": float(parts[3]),
                        "bbox_height": float(parts[4]),
                        "split": split,
                    })
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
    return annotations


def load_yolo_labels_from_dir(label_dir: Path, split: str = "train") -> Tuple[List[dict], List[str]]:
    """Load all YOLO labels from a directory.

    Returns:
        Tuple of (list of annotations, list of image filenames)
    """
    all_annotations = []
    all_images = []

    for label_file in sorted(label_dir.glob("*.txt")):
        filename = label_file.name
        image_name = filename.replace(".txt", ".png")
        all_images.append(image_name)

        annotations = parse_yolo_label_file(label_file, filename, split)
        all_annotations.extend(annotations)

    return all_annotations, all_images


def create_kitti_dataframe(label_dir: Path, image_dir: Path, split: str = "train") -> daft.DataFrame:
    """Create a Daft DataFrame from YOLO label directory.

    This properly handles the multi-line YOLO format where each file
    contains multiple object annotations.
    """
    all_annotations = []
    all_images = []
    all_image_paths = []

    for label_file in sorted(label_dir.glob("*.txt")):
        filename = label_file.name
        image_name = filename.replace(".txt", ".png")
        image_path = str(image_dir / image_name)

        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    all_annotations.append({
                        "filename": filename,
                        "class_id": int(parts[0]),
                        "bbox_x_center": float(parts[1]),
                        "bbox_y_center": float(parts[2]),
                        "bbox_width": float(parts[3]),
                        "bbox_height": float(parts[4]),
                        "split": split,
                        "image_path": image_path,
                    })

    if not all_annotations:
        raise ValueError(f"No annotations found in {label_dir}")

    return daft.from_pylist(all_annotations)

KITTI_ZIP_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip"
KITTI_YAML_URL = "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/kitti.yaml"


def download_kitti(
    root_dir: str = "data/kitti",
    chunk_size: int = 8192,
    max_retries: int = 5,
    timeout: int = 600,
) -> Path:
    """Download and extract KITTI dataset with streaming and retries.

    Args:
        root_dir: Directory to save data
        chunk_size: Stream download in chunks
        max_retries: Number of retry attempts on failure
        timeout: Request timeout in seconds
    """
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    zip_path = root / "kitti.zip"

    # Download zip if not exists or partial
    if not zip_path.exists() or zip_path.stat().st_size < 390_000_000:
        print(f"Downloading KITTI dataset from {KITTI_ZIP_URL}...")
        for attempt in range(max_retries):
            try:
                with requests.get(KITTI_ZIP_URL, timeout=timeout, stream=True) as response:
                    response.raise_for_status()
                    total_size = int(response.headers.get("content-length", 0))
                    print(f"Total size: {total_size / (1024**2):.1f} MB")

                    downloaded = 0
                    with open(zip_path, "wb") as f:
                        for chunk in response.iter_content(chunk_size=chunk_size):
                            if chunk:
                                f.write(chunk)
                                downloaded += len(chunk)
                                if total_size > 0:
                                    pct = downloaded / total_size * 100
                                    print(f"\rDownloaded: {downloaded / (1024**2):.1f} MB ({pct:.1f}%)", end="")
                    print()  # newline after progress
                break
            except (requests.exceptions.RequestException, IOError) as e:
                print(f"\nAttempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt == max_retries - 1:
                    raise
                print("Retrying...")
    else:
        print(f"ZIP already exists at {zip_path}")

    # Extract
    extract_dir = root / "kitti"
    if not extract_dir.exists():
        print("Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(root)
        print(f"Extracted to {extract_dir}")

    # Download YAML config
    yaml_path = root / "kitti.yaml"
    if not yaml_path.exists():
        print("Downloading kitti.yaml...")
        response = requests.get(KITTI_YAML_URL, timeout=30)
        response.raise_for_status()
        yaml_path.write_bytes(response.content)

    return extract_dir


def get_kitti_structure(root_dir: str = "data/kitti") -> dict[str, Path]:
    """Return paths to KITTI directories."""
    root = Path(root_dir)
    return {
        "root": root,
        "train_images": root / "images" / "train",
        "val_images": root / "images" / "val",
        "train_labels": root / "labels" / "train",
        "val_labels": root / "labels" / "val",
        "yaml": root / "kitti.yaml",
    }
