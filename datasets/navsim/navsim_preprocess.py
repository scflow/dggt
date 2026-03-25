import json
import pickle
import shutil
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


NAVSIM_DYNAMIC_CLASSES = {"vehicle", "pedestrian", "bicycle"}
NAVSIM_HUMAN_CLASSES = {"pedestrian", "bicycle"}
NAVSIM_VEHICLE_CLASSES = {"vehicle"}

# Keep DGGT compatibility: 1-view reads *_0, so map front camera to view 0.
DEFAULT_CAMERA_ORDER = ("CAM_F0", "CAM_L0", "CAM_R0")


class BoundingBoxIndex:
    X = 0
    Y = 1
    Z = 2
    LENGTH = 3
    WIDTH = 4
    HEIGHT = 5
    HEADING = 6
    POSITION = slice(X, Z + 1)
    DIMENSION = slice(LENGTH, HEIGHT + 1)


def _rotation_3d_in_axis(points: np.ndarray, angles: np.ndarray, axis: int = 0) -> np.ndarray:
    """Rotate 3D box corners by angles according to axis."""
    rot_sin = np.sin(angles)
    rot_cos = np.cos(angles)
    ones = np.ones_like(rot_cos)
    zeros = np.zeros_like(rot_cos)
    if axis == 1:
        rot_mat_t = np.stack(
            [
                np.stack([rot_cos, zeros, -rot_sin]),
                np.stack([zeros, ones, zeros]),
                np.stack([rot_sin, zeros, rot_cos]),
            ]
        )
    elif axis == 2 or axis == -1:
        rot_mat_t = np.stack(
            [
                np.stack([rot_cos, -rot_sin, zeros]),
                np.stack([rot_sin, rot_cos, zeros]),
                np.stack([zeros, zeros, ones]),
            ]
        )
    elif axis == 0:
        rot_mat_t = np.stack(
            [
                np.stack([zeros, rot_cos, -rot_sin]),
                np.stack([zeros, rot_sin, rot_cos]),
                np.stack([ones, zeros, zeros]),
            ]
        )
    else:
        raise ValueError(f"axis should be one of [0, 1, 2], got {axis}")
    return np.einsum("aij,jka->aik", points, rot_mat_t)


def _transform_points_to_image(
    points: np.ndarray,
    intrinsic: np.ndarray,
    image_shape: Tuple[int, int],
    eps: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Project points in camera coordinates into image space.
    Returns image-plane points and a visibility mask.
    """
    pts_2d = points @ intrinsic.T
    depths = pts_2d[..., 2:3]
    visible = depths[..., 0] > eps
    pts_2d = pts_2d[..., :2] / np.maximum(depths, eps)

    height, width = image_shape
    visible = (
        visible
        & (pts_2d[..., 0] >= 0)
        & (pts_2d[..., 0] < width)
        & (pts_2d[..., 1] >= 0)
        & (pts_2d[..., 1] < height)
    )
    return pts_2d, visible


def _transform_annotations_to_camera(
    boxes: np.ndarray,
    sensor2lidar_rotation: np.ndarray,
    sensor2lidar_translation: np.ndarray,
) -> np.ndarray:
    """
    Convert NAVSIM local boxes into camera coordinates.
    The current training pipeline only needs coarse 2D dynamic masks,
    so we keep camera-frame centers/dimensions and use a zero camera-frame
    yaw as a conservative approximation.
    """
    locs = boxes[:, BoundingBoxIndex.POSITION]
    dims_cam = boxes[:, [BoundingBoxIndex.LENGTH, BoundingBoxIndex.HEIGHT, BoundingBoxIndex.WIDTH]]
    rots_cam = np.zeros((len(boxes), 1), dtype=np.float32)

    lidar2cam_r = np.linalg.inv(sensor2lidar_rotation)
    lidar2cam_t = sensor2lidar_translation @ lidar2cam_r.T
    lidar2cam_rt = np.eye(4)
    lidar2cam_rt[:3, :3] = lidar2cam_r.T
    lidar2cam_rt[3, :3] = -lidar2cam_t

    locs_cam = np.concatenate([locs, np.ones_like(locs)[:, :1]], axis=-1)
    locs_cam = lidar2cam_rt.T @ locs_cam.T
    locs_cam = locs_cam.T[:, :-1]
    return np.concatenate([locs_cam, dims_cam, rots_cam], axis=-1)


def _read_image_size(image_path: Path) -> Tuple[int, int]:
    with open(image_path, "rb") as fp:
        header = fp.read(26)

    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height = struct.unpack(">II", header[16:24])
        return height, width

    if header[:2] != b"\xff\xd8":
        raise ValueError(f"Unsupported image format: {image_path}")

    with open(image_path, "rb") as fp:
        fp.read(2)
        while True:
            marker_prefix = fp.read(1)
            if not marker_prefix:
                break
            if marker_prefix != b"\xff":
                continue
            marker = fp.read(1)
            while marker == b"\xff":
                marker = fp.read(1)
            if marker in {b"\xc0", b"\xc1", b"\xc2", b"\xc3", b"\xc5", b"\xc6", b"\xc7", b"\xc9", b"\xca", b"\xcb", b"\xcd", b"\xce", b"\xcf"}:
                segment_length = struct.unpack(">H", fp.read(2))[0]
                fp.read(1)
                height, width = struct.unpack(">HH", fp.read(4))
                return height, width
            if marker in {b"\xd8", b"\xd9"}:
                continue
            segment_length = struct.unpack(">H", fp.read(2))[0]
            fp.seek(segment_length - 2, 1)

    raise ValueError(f"Could not determine image size for: {image_path}")


def _write_grayscale_png(image_path: Path, mask: np.ndarray) -> None:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    height, width = mask.shape
    raw = b"".join(b"\x00" + mask[row].tobytes() for row in range(height))
    compressed = zlib.compress(raw)

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + chunk_type
            + data
            + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
        )

    png = [
        b"\x89PNG\r\n\x1a\n",
        _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)),
        _chunk(b"IDAT", compressed),
        _chunk(b"IEND", b""),
    ]
    image_path.write_bytes(b"".join(png))


def _camera_box_corners(boxes: np.ndarray, intrinsic: np.ndarray, image_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Project 3D boxes in camera coordinates to image corners.
    Returns projected corners and a per-box visibility mask.
    """
    if len(boxes) == 0:
        return np.zeros((0, 8, 2), dtype=np.float32), np.zeros((0,), dtype=bool)

    box_positions = boxes[:, BoundingBoxIndex.POSITION]
    box_dimensions = boxes[:, BoundingBoxIndex.DIMENSION]
    box_heading = boxes[:, BoundingBoxIndex.HEADING]

    corners_norm = np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)
    corners_norm = corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]]
    corners_norm = corners_norm - np.array([0.5, 0.5, 0.5])

    corners = box_dimensions.reshape([-1, 1, 3]) * corners_norm.reshape([1, 8, 3])
    corners = _rotation_3d_in_axis(corners, box_heading, axis=1)
    corners += box_positions.reshape(-1, 1, 3)

    projected, visible = _transform_points_to_image(corners.reshape(-1, 3), intrinsic, image_shape)
    projected = projected.reshape(-1, 8, 2)
    visible = visible.reshape(-1, 8)
    return projected, visible.any(axis=-1)


class NavsimProcessor:
    """
    Minimal NAVSIM -> DGGT export for training.

    Required outputs for current DGGT training:
    - images/
    - dynamic_masks/human
    - dynamic_masks/vehicle
    - dynamic_masks/all

    The user must run dggt/datasets/tools/extract_masks.py afterwards to generate:
    - sky_masks/
    - fine_dynamic_masks/
    """

    def __init__(
        self,
        load_dir: str,
        save_dir: str,
        split: str = "mini",
        process_keys: Sequence[str] = ("images", "dynamic_masks"),
        process_id_list: Sequence[int] | None = None,
        workers: int = 1,
        camera_order: Sequence[str] = DEFAULT_CAMERA_ORDER,
    ):
        self.data_root = Path(load_dir)
        self.split = split
        self.process_keys = list(process_keys)
        self.workers = workers
        self.camera_order = list(camera_order)

        self.log_root, self.sensor_root = self._resolve_input_roots(self.data_root, split)

        self.log_files = sorted(self.log_root.glob("*.pkl"))
        if process_id_list is None:
            self.process_id_list = list(range(len(self.log_files)))
        else:
            self.process_id_list = [int(idx) for idx in process_id_list]

        self.save_dir = Path(save_dir) / split
        self.create_folder()

    def __len__(self) -> int:
        return len(self.log_files)

    @staticmethod
    def _resolve_input_roots(data_root: Path, split: str) -> Tuple[Path, Path]:
        candidates = [
            (data_root / "navsim_logs" / split, data_root / "sensor_blobs" / split),
            (data_root / "mini_navsim_logs" / split, data_root / "openscene-v1.1" / "sensor_blobs" / split),
        ]
        for log_root, sensor_root in candidates:
            if log_root.is_dir() and sensor_root.is_dir():
                return log_root, sensor_root

        checked = "\n".join(f"- logs: {log_root}\n  sensors: {sensor_root}" for log_root, sensor_root in candidates)
        raise FileNotFoundError(
            "Could not resolve NAVSIM input layout from --data_root. Checked:\n"
            f"{checked}"
        )

    def create_folder(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        for idx in self.process_id_list:
            scene_dir = self.save_dir / f"{idx:03d}"
            if "images" in self.process_keys:
                (scene_dir / "images").mkdir(parents=True, exist_ok=True)
            if "dynamic_masks" in self.process_keys:
                (scene_dir / "dynamic_masks" / "all").mkdir(parents=True, exist_ok=True)
                (scene_dir / "dynamic_masks" / "human").mkdir(parents=True, exist_ok=True)
                (scene_dir / "dynamic_masks" / "vehicle").mkdir(parents=True, exist_ok=True)
            meta_path = scene_dir / "meta.json"
            if not meta_path.exists():
                meta_path.write_text("{}")

    def convert(self) -> None:
        for idx in self.process_id_list:
            self.convert_one(idx)

    def convert_one(self, scene_idx: int) -> None:
        log_path = self.log_files[scene_idx]
        if not (self.sensor_root / log_path.stem).is_dir():
            print(f"[navsim] skip scene {scene_idx:03d}: missing sensor blobs for {log_path.stem}")
            return
        scene_dir = self.save_dir / f"{scene_idx:03d}"
        with open(log_path, "rb") as fp:
            frames: List[Dict] = pickle.load(fp)

        if "images" in self.process_keys:
            self.save_images(frames, scene_dir)
        if "dynamic_masks" in self.process_keys:
            self.save_dynamic_masks(frames, scene_dir)

        metadata = {
            "source_log_name": log_path.stem,
            "source_log_path": str(log_path),
            "num_frames": len(frames),
            "camera_order": self.camera_order,
        }
        (scene_dir / "meta.json").write_text(json.dumps(metadata, indent=2))

    def save_images(self, frames: Sequence[Dict], scene_dir: Path) -> None:
        image_dir = scene_dir / "images"
        for frame_idx, frame in enumerate(frames):
            for cam_idx, cam_name in enumerate(self.camera_order):
                camera_dict = frame["cams"].get(cam_name)
                if not camera_dict or "data_path" not in camera_dict:
                    continue
                source_path = self.sensor_root / camera_dict["data_path"]
                if not source_path.is_file():
                    continue
                target_path = image_dir / f"{frame_idx:03d}_{cam_idx}.jpg"
                if target_path.exists():
                    continue
                shutil.copy2(source_path, target_path)

    def save_dynamic_masks(self, frames: Sequence[Dict], scene_dir: Path) -> None:
        all_dir = scene_dir / "dynamic_masks" / "all"
        human_dir = scene_dir / "dynamic_masks" / "human"
        vehicle_dir = scene_dir / "dynamic_masks" / "vehicle"

        for frame_idx, frame in enumerate(frames):
            boxes = np.asarray(frame["anns"]["gt_boxes"], dtype=np.float32)
            names = np.asarray(frame["anns"]["gt_names"])

            for cam_idx, cam_name in enumerate(self.camera_order):
                target_image_path = scene_dir / "images" / f"{frame_idx:03d}_{cam_idx}.jpg"
                if not target_image_path.is_file():
                    continue
                image_shape = _read_image_size(target_image_path)
                camera_dict = frame["cams"].get(cam_name)
                if not camera_dict:
                    continue
                sensor2lidar_rotation = np.asarray(camera_dict["sensor2lidar_rotation"], dtype=np.float32)
                sensor2lidar_translation = np.asarray(camera_dict["sensor2lidar_translation"], dtype=np.float32)
                intrinsic = np.asarray(camera_dict["cam_intrinsic"], dtype=np.float32)

                human_mask = np.zeros(image_shape, dtype=np.uint8)
                vehicle_mask = np.zeros(image_shape, dtype=np.uint8)

                if len(boxes) > 0:
                    camera_boxes = _transform_annotations_to_camera(
                        boxes,
                        sensor2lidar_rotation=sensor2lidar_rotation,
                        sensor2lidar_translation=sensor2lidar_translation,
                    )
                    projected_corners, box_visible = _camera_box_corners(
                        camera_boxes,
                        intrinsic=intrinsic,
                        image_shape=image_shape,
                    )

                    for box_idx, visible in enumerate(box_visible):
                        name = str(names[box_idx])
                        if name not in NAVSIM_DYNAMIC_CLASSES or not visible:
                            continue
                        corners = projected_corners[box_idx]
                        x_min = int(np.clip(np.min(corners[:, 0]), 0, image_shape[1] - 1))
                        x_max = int(np.clip(np.max(corners[:, 0]), 0, image_shape[1] - 1))
                        y_min = int(np.clip(np.min(corners[:, 1]), 0, image_shape[0] - 1))
                        y_max = int(np.clip(np.max(corners[:, 1]), 0, image_shape[0] - 1))
                        if x_max <= x_min or y_max <= y_min:
                            continue

                        if name in NAVSIM_HUMAN_CLASSES:
                            human_mask[y_min:y_max, x_min:x_max] = 255
                        if name in NAVSIM_VEHICLE_CLASSES:
                            vehicle_mask[y_min:y_max, x_min:x_max] = 255

                all_mask = np.maximum(human_mask, vehicle_mask)
                _write_grayscale_png(all_dir / f"{frame_idx:03d}_{cam_idx}.png", all_mask)
                _write_grayscale_png(human_dir / f"{frame_idx:03d}_{cam_idx}.png", human_mask)
                _write_grayscale_png(vehicle_dir / f"{frame_idx:03d}_{cam_idx}.png", vehicle_mask)
