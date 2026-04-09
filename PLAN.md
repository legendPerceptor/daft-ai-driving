# Plan: Daft for KITTI Autonomous Driving Dataset Processing

## Context

- **Dataset**: KITTI (Karlsruhe Institute of Technology & Toyota Technological Institute at Chicago)
- **Task**: Apply Daft (modern Python dataFrame library) to process and analyze KITTI object detection datasets
- **Source**: Ultralytics YOLO KITTI format (7,481 images: 5,985 train + 1,496 val)
- **Classes**: car, van, truck, pedestrian, person_sitting, cyclist, tram, misc (8 classes)
- **Format**: YOLO-style TXT label files + PNG images + YAML config

## Dataset Structure (YOLO Format)

```
data/kitti/
├── images/
│   ├── train/   # 5985 PNG files
│   └── val/     # 1496 PNG files
├── labels/
│   ├── train/   # 5985 TXT files (YOLO bbox format)
│   └── val/     # 1496 TXT files
└── kitti.yaml   # Dataset config
```

**Label Format (YOLO TXT)**:
```
<class_id> <x_center> <y_center> <width> <height>  # normalized [0, 1]
```

---

## Implementation Status

### Phase 1: Data Ingestion & Schema Definition ✅
- [x] `src/kitti_dataset.py` - Download from Ultralytics assets + organize
- [x] `src/kitti_schema.py` - Daft schema definitions (8 classes, YOLO format)
- [x] `src/kitti_pipeline.py` - `load_full_kitti()` ingests all labels

### Phase 2: Exploratory Data Analysis (EDA) ✅
- [x] `src/kitti_eda.py` - `load_yolo_labels()`, `class_distribution()`, `bbox_statistics()`
- [x] `src/kitti_pipeline.py` - `analyze_kitti()` runs full analysis

### Phase 3: Advanced Analytics ✅
- [x] `src/kitti_analytics.py` - `filter_by_size()`, `filter_by_class()`, `create_size_categories()`

### Phase 4: Integration & Pipeline ✅
- [x] `src/kitti_pipeline.py` - `export_kitti_parquet()` for ML training

---

## Project Structure

```
daft-ai-driving/
├── pyproject.toml          # Dependencies (daft>=0.7.7, pandas, matplotlib, etc.)
├── PLAN.md                 # This plan
├── README.md               # Project readme
├── example.py              # Usage examples
└── src/
    ├── __init__.py         # Package exports
    ├── kitti_schema.py     # Schema definitions
    ├── kitti_dataset.py    # Download & organization
    ├── kitti_eda.py        # Exploratory data analysis
    ├── kitti_analytics.py  # Advanced filtering & analytics
    └── kitti_pipeline.py   # End-to-end pipeline
```

---

## Usage

```bash
# Activate virtual environment
uv sync  # or source .venv/bin/activate

# Download KITTI dataset
python example.py --download

# Run full analysis
python example.py --analyze

# Export to Parquet for ML
python example.py --export

# Or use programmatically:
from src import download_kitti, analyze_kitti
download_kitti()
results = analyze_kitti()
```

---

## Dependencies

```
daft>=0.7.7
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
pillow>=10.0
pyyaml>=6.0
requests>=2.28
```

---

## Verification

- [x] Project structure created
- [x] Dependencies installed via uv
- [x] Daft 0.7.7 verified working
- [ ] KITTI dataset downloads and organizes correctly
- [ ] Daft DataFrame ingests all 7,481 labels
- [ ] Class distribution matches expected counts
- [ ] Bounding box statistics computed correctly
- [ ] Parquet export produces valid files
- [ ] Pipeline runs end-to-end without errors
