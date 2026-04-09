"""Schema definitions for KITTI dataset."""

from daft import DataType

# KITTI class mapping (YOLO format uses numeric IDs 0-7)
KITTI_CLASSES = {
    0: "car",
    1: "van",
    2: "truck",
    3: "pedestrian",
    4: "person_sitting",
    5: "cyclist",
    6: "tram",
    7: "misc",
}

# Reverse mapping
KITTI_CLASS_TO_ID = {v: k for k, v in KITTI_CLASSES.items()}

# Daft schema for YOLO format labels
YOLO_LABEL_SCHEMA = {
    "class_id": DataType.int32(),
    "bbox_x_center": DataType.float32(),
    "bbox_y_center": DataType.float32(),
    "bbox_width": DataType.float32(),
    "bbox_height": DataType.float32(),
}

# Daft schema for full KITTI annotations
KITTI_FULL_SCHEMA = {
    "image_path": DataType.string(),
    "class_name": DataType.string(),
    "truncated": DataType.float32(),
    "occluded": DataType.int32(),
    "alpha": DataType.float32(),
    "bbox_left": DataType.float32(),
    "bbox_top": DataType.float32(),
    "bbox_right": DataType.float32(),
    "bbox_bottom": DataType.float32(),
    "height_3d": DataType.float32(),
    "width_3d": DataType.float32(),
    "length_3d": DataType.float32(),
    "loc_x": DataType.float32(),
    "loc_y": DataType.float32(),
    "loc_z": DataType.float32(),
    "rotation_y": DataType.float32(),
}
