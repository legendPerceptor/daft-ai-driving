# Daft for KITTI Autonomous Driving Dataset

使用 [Daft](https://www.getdaft.io/) 高效处理和分析 KITTI 自动驾驶数据集。

## 项目概述

- **数据集**: KITTI (Karlsruhe Institute of Technology) 物体检测数据集
- **规模**: 7,481 图像 (5,985 训练 + 1,496 验证)，40,570+ 标注框
- **类别**: car, van, truck, pedestrian, person_sitting, cyclist, tram, misc (8类)
- **格式**: YOLO-style TXT 标签 + PNG 图像

## Daft 的核心优势

### 1. 声明式 API - 简洁直观

```python
# Daft: 链式调用，声明式表达数据处理流程
result = (
    df.groupby("class_id")
    .agg([f.count(daft.col("class_id")).alias("count")])
    .sort("class_id")
    .collect()
)
```

对比传统方式需要写多行循环和临时变量，Daft 一行链式调用完成分组、聚合、排序。

### 2. 统一的数据抽象 - 文本/Parquet/图像混合处理

Daft 不需要分别处理 CSV、Parquet、图像文件 URL：

```python
# 一次性加载多个目录的数据，自动合并 schema
train_labels = load_yolo_labels("data/kitti/labels/train")
val_labels = load_yolo_labels("data/kitti/labels/val")
df = train_labels.concat(val_labels)  # 类型安全的 DataFrame 拼接
```

### 3. 延迟执行 (Lazy Evaluation) + 优化执行

Daft 使用延迟执行，只有调用 `.collect()` 时才真正执行计算图，自动优化执行计划：

```python
# 多次链式操作不会立即执行
filtered = df.filter(daft.col("class_name") == "car")
aggregated = filtered.groupby("bbox_size").agg([...])
# 实际只执行一次，Daift 自动融合 filter 和 agg
result = aggregated.collect()
```

### 4. 丰富的表达式函数 - 无需 UDF

内置大量向量化函数，避免编写 Python 循环：

```python
# 复杂条件用 when/then/otherwise 表达
df = df.with_column(
    "size_category",
    f.when(area < 0.01, daft.lit("small"))
     .when(area < 0.05, daft.lit("medium"))
     .otherwise(daft.lit("large")),
)

# 向量化的数学运算
f.avg(daft.col("bbox_width") / daft.col("bbox_height"))  # 计算平均宽高比
```

### 5. 轻松导出为 ML 训练格式

一行导出 Parquet，直接用于训练：

```python
df.collect().write_parquet("data/kitti_processed.parquet")
```

## 功能模块

| 模块 | 功能 |
|------|------|
| `kitti_dataset.py` | 下载和组织 KITTI 数据集 |
| `kitti_schema.py` | 8 类目标检测的 Daft Schema 定义 |
| `kitti_eda.py` | 探索性数据分析 (EDA) |
| `kitti_analytics.py` | 高级分析 (过滤、分类、统计) |
| `kitti_pipeline.py` | 端到端处理流水线 |

## 使用示例

```bash
# 下载数据集
python example.py --download

# 运行完整分析
python example.py --analyze

# 导出为 Parquet
python example.py --export
```

### Python API

```python
from src import download_kitti, analyze_kitti, load_full_kitti
from src.kitti_analytics import filter_by_class, create_size_categories

# 下载数据
download_kitti()

# 完整分析
results = analyze_kitti("data/kitti")
print(f"总标注数: {results['total_annotations']}")

# 加载完整数据
df = load_full_kitti("data/kitti")

# 按类别过滤
cars = filter_by_class(df, ["car", "van"])

# 添加尺寸分类
categorized = create_size_categories(df)
```

## 分析结果示例

```
=== Class Distribution ===
   class_id  count      class_name
0         0  28742             car
1         3   4487      pedestrian
2         1   2914             van
3         5   1627         cyclist
4         7    973            misc
5         2   1094           truck
6         6    511            tram
7         4    222  person_sitting

=== Objects per Image ===
   avg_objects  max_objects  min_objects
0     5.423072           22            1
```

## 依赖

```
daft>=0.7.7
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
pillow>=10.0
pyyaml>=6.0
requests>=2.28
```

## 安装

```bash
cd daft-ai-driving
uv sync
source .venv/bin/activate
```
