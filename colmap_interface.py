import argparse
import math
import os
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import cv2  # type: ignore[import-not-found]
import numpy as np
import pycolmap  # type: ignore[import-not-found]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from .parallel_executor import ParallelExecutor
    from . import mask_utils as mask_utils

else:
    try:
        from .parallel_executor import ParallelExecutor
        from . import mask_utils
    except ImportError:  # Allow running as a script without package context
        from parallel_executor import ParallelExecutor
        import mask_utils

import logging

logger = logging.getLogger(__name__)


class DepthProjection(str, Enum):
    """How depth maps and pixel grids relate to camera geometry."""

    EQUIRECTANGULAR = "equirectangular"
    PINHOLE = "pinhole"


@dataclass(slots=True)
class SceneBoundingBox:
    min: np.ndarray
    max: np.ndarray
    center: np.ndarray
    extent: float


def compute_relative_pose(
    R1: np.ndarray, t1: np.ndarray, R2: np.ndarray, t2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the relative pose (R_rel, t_rel) from camera 1 to camera 2.
    Args:
        R1: Rotation matrix of camera 1 (3x3)
        t1: Translation vector of camera 1 (3,)
        R2: Rotation matrix of camera 2 (3x3)
        t2: Translation vector of camera 2 (3,)
    Returns:
        R_rel: Relative rotation matrix (3x3)
        t_rel: Relative translation vector (3,)
    """
    R_rel = R2 @ R1.T
    t_rel = t2 - R_rel @ t1
    return R_rel, t_rel


def spherical_img_from_cam(image_size: tuple[int, int], rays_in_cam: np.ndarray) -> np.ndarray:
    """Project rays into a 360 panorama (spherical) image. (copied from colmap)
    Args:
        image_size: (width, height) of the equirectangular image
        rays_in_cam: (N, 3) array of 3D ray directions in camera coordinates
    Returns:
        uv: (N, 2) array of pixel coordinates in the equirectangular image
    """
    if image_size[0] != image_size[1] * 2:
        raise ValueError("Only 360° panoramas are supported.")
    if rays_in_cam.ndim != 2 or rays_in_cam.shape[1] != 3:
        raise ValueError(f"{rays_in_cam.shape=} but expected (N,3).")
    r = rays_in_cam.T
    yaw = np.arctan2(r[0], r[2])
    pitch = -np.arctan2(r[1], np.linalg.norm(r[[0, 2]], axis=0))
    u = (1 + yaw / np.pi) / 2
    v = (1 - pitch * 2 / np.pi) / 2
    uv = np.stack([u, v], -1) * np.array(image_size)
    return cast(np.ndarray, uv)


def spherical_uvd_to_ray_in_cam(uvd: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Convert equirectangular pixel coordinates and depth to 3D rays in camera coordinates.
    Args:
        uvd: (N, 3) array of (u, v, depth) in the equirectangular image
        image_size: (width, height) of the equirectangular image
    Returns:
        rays_in_cam: (N, 3) array of 3D ray directions in camera coordinates
    """
    if image_size[0] != image_size[1] * 2:
        raise ValueError("Only 360° panoramas are supported.")
    if uvd.ndim != 2 or uvd.shape[1] != 3:
        raise ValueError(f"{uvd.shape=} but expected (N,3).")
    u = uvd[:, 0] / image_size[0]
    v = uvd[:, 1] / image_size[1]
    depth = uvd[:, 2]
    yaw = (u * 2 - 1) * np.pi
    pitch = (1 - 2 * v) * np.pi / 2
    x = depth * np.sin(yaw) * np.cos(pitch)
    y = -depth * np.sin(pitch)
    z = depth * np.cos(yaw) * np.cos(pitch)
    rays_in_cam = np.stack([x, y, z], -1)
    return cast(np.ndarray, rays_in_cam)


def perspective_uvd_to_ray_in_cam(uvd: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Convert pinhole pixel coordinates and z-depth to 3D points in camera coordinates.

    Same role as ``spherical_uvd_to_ray_in_cam`` for perspective cameras: each row is a
    camera-frame 3D point (not a unit direction). Depth ``Z`` is along the camera z-axis
    (COLMAP-style).

    Args:
        uvd: (N, 3) array of (u, v, Z) with pixel coordinates and z-depth.
        K: (3, 3) intrinsics matrix in the same pixel grid as ``u`` and ``v`` (pass a
            scaled K when the depth map resolution differs from calibration).

    Returns:
        points_in_cam: (N, 3) array of 3D points in camera coordinates.
    """
    if uvd.ndim != 2 or uvd.shape[1] != 3:
        raise ValueError(f"{uvd.shape=} but expected (N, 3).")
    if K.shape != (3, 3):
        raise ValueError(f"{K.shape=} but expected (3, 3).")
    uvd_f = np.asarray(uvd, dtype=np.float64)
    K_f = np.asarray(K, dtype=np.float64)
    homog = np.column_stack([uvd_f[:, 0], uvd_f[:, 1], np.ones(uvd_f.shape[0], dtype=np.float64)])
    invK_T = np.linalg.inv(K_f).T
    dirs = homog @ invK_T
    z = uvd_f[:, 2:3]
    points = dirs * z
    return cast(np.ndarray, points)


class ColmapInterface:
    def __init__(
        self,
        workfolder: Path,
        model_path: Path = Path("sparse"),
        image_folder: Path = Path("images"),
        panorama_folder: Path | None = None,
        mask_folder: Path | None = None,
        segmentation_folder: Path | None = None,
        ignore_mask_ids: list[int] | None = None,
        n_min_tracks: int = 3,
        metric_scale: float = 1.0,
        verbose: bool = False,
    ) -> None:
        self.workfolder = workfolder.resolve()
        self.metric_scale = metric_scale
        self.verbose = verbose

        self.mask_folder = mask_folder
        self.segmentation_folder = segmentation_folder
        self.ignore_mask_ids = ignore_mask_ids if ignore_mask_ids is not None else []

        if model_path.is_absolute():
            self.model_path = model_path
        else:
            self.model_path = self.workfolder / model_path

        if image_folder.is_absolute():
            self.image_folder = image_folder
        else:
            self.image_folder = self.workfolder / image_folder

        self.pano_face_mask_folder = None
        self.panorama_folder = None

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model path {model_path} does not exist")

        if not self.image_folder.exists():
            logger.warning("Image folder %s does not exist", image_folder)

        # panorama case:
        if panorama_folder is not None:
            self.pano_face_mask_folder = self.workfolder / "binary_masks"
            if not self.pano_face_mask_folder.exists():
                self.pano_face_mask_folder = None

            if panorama_folder.is_absolute():
                self.panorama_folder = panorama_folder
            else:
                self.panorama_folder = self.workfolder / panorama_folder
            if not self.panorama_folder.exists():
                raise FileNotFoundError(f"Panorama folder {panorama_folder} does not exist")

        self.recon = pycolmap.Reconstruction(str(self.model_path))

        if not math.isfinite(metric_scale) or metric_scale <= 0:
            raise ValueError("metric_scale must be finite and positive, got %r" % (metric_scale,))
        if not math.isclose(metric_scale, 1.0):
            sim3 = pycolmap.Sim3d(
                float(metric_scale),
                pycolmap.Rotation3d(),
                np.zeros((3, 1), dtype=np.float64),
            )
            self.recon.transform(sim3)
            logger.info(
                "Applied metric_scale=%s to COLMAP reconstruction (uniform world scaling)",
                metric_scale,
            )

        self.n_min_tracks = n_min_tracks

        # active point ids with minimum number of tracks
        self.active_point_ids = [
            pid for pid, p3d in self.recon.points3D.items() if p3d.track.length() >= self.n_min_tracks
        ]

        # stores the cached point ids per image_id
        self._image_point_ids: dict[int, list[int]] = {}

        # cache frame neighbors for each frame
        self._frame_neighbors: dict[int, list[int]] = {}

        # merged point ids per frame (for neighbor search); built lazily, safe for parallel precompute
        self._frame_point_ids_cache: dict[int, list[int]] = {}
        self._frame_point_ids_lock = threading.Lock()

        self._frame_info_cache: dict[int, dict[str, Any]] = {}
        self._frame_info_lock = threading.Lock()

        # caches for per-point estimated normals (filled by ensure_point_normals)
        self._estimated_point_normal: dict[int, np.ndarray] = {}
        self._image_centers: dict[int, np.ndarray] = {}

        # xyz and normal information in the order of active_point_ids
        self._active_xyz: np.ndarray
        self._active_normals: np.ndarray

        self._scene_bbox: SceneBoundingBox | None = None

        self._estimate_point_normals_and_active_point_state()
        self._ensure_image_point_ids_cached()

        logger.info("Active point number (vis=%d): %d", self.n_min_tracks, len(self.active_point_ids))

    def _estimate_point_normals_and_active_point_state(self) -> None:
        """Estimate and cache an outward normal for each active SfM point.

        For each ``pid`` in ``self.active_point_ids``, the normal is the (normalised)
        average of unit vectors from the point to the camera center of every image
        that observes it. Idempotent: returns immediately on subsequent calls.
        updates active_point_ids list and generates _image_centers, _active_xyz, _active_normals
        """
        if len(self._estimated_point_normal) > 0:
            return
        t_start = time.time()
        # Pre-compute camera centers for every image once.
        for image_id, image in self.recon.images.items():
            pose = image.cam_from_world()
            R = pose.rotation.matrix()
            t = pose.translation
            self._image_centers[int(image_id)] = (-R.T @ t).astype(np.float64)

        normals: dict[int, np.ndarray] = {}
        n_skipped = 0
        for pid in self.active_point_ids:
            p3d = self.recon.points3D[pid]
            xyz = np.asarray(p3d.xyz, dtype=np.float64)
            track_image_ids = [int(el.image_id) for el in p3d.track.elements]
            if not track_image_ids:
                continue
            centers = np.stack([self._image_centers[i] for i in track_image_ids if i in self._image_centers], axis=0)
            if centers.shape[0] == 0:
                continue
            dirs = centers - xyz
            lengths = np.linalg.norm(dirs, axis=1, keepdims=True)
            ok = lengths.ravel() > 1e-9
            if not np.any(ok):
                n_skipped += 1
                continue
            unit_dirs = dirs[ok] / lengths[ok]
            avg = unit_dirs.mean(axis=0)
            norm = float(np.linalg.norm(avg))
            if norm < 1e-9:
                n_skipped += 1
                continue
            normals[int(pid)] = (avg / norm).astype(np.float64)

        self._estimated_point_normal = normals

        # filter out point ids that don't have a normal
        self.active_point_ids = [pid for pid in self.active_point_ids if pid in self._estimated_point_normal]

        self._active_xyz = np.array([self.recon.points3D[int(p)].xyz for p in self.active_point_ids], dtype=np.float64)
        self._active_normals = np.stack([self._estimated_point_normal[int(p)] for p in self.active_point_ids], axis=0)

        logger.info(
            "Estimated point normals: %d / %d active points (skipped %d) in %.2fs",
            len(normals),
            len(self.active_point_ids),
            n_skipped,
            time.time() - t_start,
        )

    def _ensure_image_point_ids_cached(self) -> None:
        if self._image_point_ids:
            return
        # Invert the index: O(total track refs) instead of O(n_images * n_active_points).
        by_image: defaultdict[int, list[int]] = defaultdict(list)
        for pid in self.active_point_ids:
            p3d = self.recon.points3D[pid]
            for image_id in {el.image_id for el in p3d.track.elements}:
                by_image[image_id].append(pid)
        self._image_point_ids = {image_id: by_image.pop(image_id, []) for image_id in self.recon.images.keys()}

    def _collect_frame_point_ids(self, frame_id: int) -> list[int]:
        """Point ids visible in a frame (same aggregation as get_frame_info), without full image dicts."""
        if frame_id not in self.recon.frames:
            raise ValueError(f"Frame ID {frame_id} not found")
        frame = self.recon.frames[frame_id]
        if frame is None:
            raise ValueError(f"Frame {frame_id} not found")
        frame_images = [(data.id, data.sensor_id.id) for data in frame.data_ids]
        frame_images.sort(key=lambda x: x[1])
        point_ids: list[int] = []
        for img_id, _sensor_id in frame_images:
            try:
                point_ids.extend(self.get_image_point_ids(img_id))
            except KeyError:
                logger.warning("Image %d in Frame %d not found in image point cache", img_id, frame_id)
        return point_ids

    def get_keyframe_mask(self, fid: int, w: int, h: int) -> np.ndarray:
        """
        Get the keyframe mask for a given frame id, resized to (h, w).
        Args:
            fid: int frame id
            w: target image width
            h: target image height
        Returns:
            np.ndarray keyframe mask at the requested size (h,w)
        """

        frame_info = self.get_frame_info(fid)
        img_mask: np.ndarray | None = None
        if self.segmentation_folder is not None and self.segmentation_folder.exists():
            keyframe_path = frame_info["keyframe_path"]
            seg_file = self.segmentation_folder / f"{keyframe_path.name}.png"
            img_mask = mask_utils.get_resized_binary_mask(seg_file, self.ignore_mask_ids, w)
        elif self.mask_folder is not None and self.mask_folder.exists():
            mask_file = self.mask_folder / f"{frame_info['keyframe_name']}.png"
            if mask_file.exists():
                img_mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                if img_mask is None:
                    raise ValueError(f"Failed to read image mask from {mask_file}")

        if img_mask is None:
            return np.ones((h, w), dtype=np.uint8) * 255
        if img_mask.shape != (h, w):
            img_mask = cv2.resize(img_mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8, copy=False)
        return img_mask

    def get_frame_point_ids(self, frame_id: int) -> list[int]:
        """Cached frame point-id list; do not mutate the returned list."""
        cached_point_ids = self._frame_point_ids_cache.get(frame_id)
        if cached_point_ids is not None:
            return cached_point_ids
        with self._frame_point_ids_lock:
            cached_point_ids = self._frame_point_ids_cache.get(frame_id)
            if cached_point_ids is None:
                cached_point_ids = self._collect_frame_point_ids(frame_id)
                self._frame_point_ids_cache[frame_id] = cached_point_ids
            return cached_point_ids

    def precompute_frame_neighbors(self, min_points: int = 10) -> None:
        parallel_executor = ParallelExecutor()
        frame_ids = self.frame_ids()
        results = parallel_executor.run_in_parallel(
            self.find_neighbor_frames,
            item_list=frame_ids,
            min_points=min_points,
            progress_desc="Precomputing frame neighbors",
        )
        # find_neighbor_frames returns list[int]; pair with frame_ids (not result[0]/[1]).
        for fid, neighbor_ids in zip(frame_ids, results, strict=True):
            if neighbor_ids is not None:
                self._frame_neighbors[fid] = neighbor_ids

    def get_frame_neighbors(self, frame_id: int) -> list[int]:
        """
        Returns the neighbors for a given frame id. You need to call precompute_frame_neighbors() first.
        Args:
            frame_id: ID of the frame to process
        Returns:
            list of neighbor frame IDs
        """
        if len(self._frame_neighbors) == 0:
            raise ValueError("Frame neighbors not precomputed. Call precompute_frame_neighbors() first.")
        return self._frame_neighbors.get(frame_id, [])

    def get_image_folder(self) -> Path:
        return self.image_folder.relative_to(self.workfolder)

    def get_workfolder(self) -> Path:
        return self.workfolder

    def frame_ids(self) -> list[int]:
        """
        Returns the frame ids sorted by the frame id.
        """
        return sorted(list(self.recon.frames.keys()))

    def image_ids(self) -> list[int]:
        return sorted(list(self.recon.images.keys()))

    def get_image_point_ids(self, image_id: int) -> list[int]:
        assert len(self._image_point_ids) > 0
        return self._image_point_ids[image_id]

    def get_active_points(self) -> list[Any]:
        return [self.recon.points3D[pid] for pid in self.active_point_ids]

    def get_active_points_xyz(self) -> list[np.ndarray]:
        return [p3d.xyz for p3d in self.get_active_points()]

    def get_active_points_rgb(self) -> list[np.ndarray]:
        return [p3d.color for p3d in self.get_active_points()]

    def get_info(self) -> dict[str, Any]:
        return {
            "num_images": self.recon.num_images(),
            "num_frames": self.recon.num_frames(),
            "num_cameras": self.recon.num_cameras(),
            "num_rigs": self.recon.num_rigs(),
            "num_points": self.recon.num_points3D(),
        }

    def get_image_info(self, image_id: int) -> dict[str, Any]:
        if image_id not in self.recon.images:
            raise ValueError(f"Image ID {image_id} not found")

        image = self.recon.images[image_id]
        camera = self.recon.cameras[image.camera_id]

        # K matrix
        K = camera.calibration_matrix()

        # Distortion params
        dist_params = camera.params[camera.extra_params_idxs()]

        # Extrinsics
        # cam_from_world() returns Rigid3d
        pose = image.cam_from_world()
        R = pose.rotation.matrix()
        t = pose.translation
        C = -R.T @ t

        # try possible image paths:
        img_path = self.workfolder / image.name
        if not img_path.exists():
            img_path = self.image_folder / image.name
        if not img_path.exists():
            img_path = self.image_folder / "images" / image.name
        if not img_path.exists():
            img_path = self.image_folder / "images_cubemap" / image.name

        return {
            "image_id": image_id,
            "image_name": image.name,
            "image_path": img_path,
            "camera_id": image.camera_id,
            "width": camera.width,
            "height": camera.height,
            "K": K,
            "distortion_params": dist_params,
            "R": R,
            "t": t,
            "c": C,
            "point_ids": self.get_image_point_ids(image_id),
        }

    def get_point_info(self, point_id: int) -> dict[str, Any]:
        if point_id not in self.recon.points3D:
            raise ValueError(f"Point ID {point_id} not found")
        p3d = self.recon.points3D[point_id]

        return {
            "point_id": point_id,
            "xyz": p3d.xyz,
            "color": p3d.color,
            "image_ids": [el.image_id for el in p3d.track.elements],
        }

    def get_points3d_xyz(self, point_ids: Iterable[int]) -> np.ndarray:
        """Return (N, 3) world-frame xyz for the given point3D ids. Raises if any id is missing."""
        ids = np.asarray(list(point_ids), dtype=np.int64)
        if ids.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        points = self.recon.points3D
        out = np.empty((ids.size, 3), dtype=np.float64)
        for i, pid in enumerate(ids):
            pid_int = int(pid)
            if pid_int not in points:
                raise ValueError(f"Point ID {pid_int} not found")
            out[i] = points[pid_int].xyz
        return out

    def get_frame_fov_point_ids(self, frame_id: int) -> np.ndarray:
        """Return active SfM point ids that fall in the FoV of the given frame.

        A point is counted as in-FoV if, for at least one of the frame's images, it
        has positive cam-frame depth, projects within the image bounds, and its
        estimated normal lies in the same hemisphere as the vector from the point to
        the camera center (``dot(n, C - P) > 0``).

        Raises ``RuntimeError`` if ``_estimated_point_normal`` is empty (i.e.
        ``ensure_point_normals`` produced no usable normals — usually a sign of an
        empty/degenerate reconstruction).
        """
        if not self._estimated_point_normal:
            raise RuntimeError(
                "ColmapInterface._estimated_point_normal is empty; "
                "cannot compute FoV point ids without estimated normals"
            )

        frame_info = self.get_frame_info(frame_id)
        image_infos = frame_info["image_infos"]
        image_ids = frame_info["image_ids"]

        point_ids = np.asarray(self.active_point_ids, dtype=np.int64)
        xyz = self._active_xyz
        normals = self._active_normals

        in_fov_any = np.zeros(point_ids.shape[0], dtype=bool)
        for image_id in image_ids:
            info = image_infos[image_id]
            R = np.asarray(info["R"], dtype=np.float64)
            t = np.asarray(info["t"], dtype=np.float64)
            K = np.asarray(info["K"], dtype=np.float64)
            w = int(info["width"])
            h = int(info["height"])
            C = self._image_centers.get(int(image_id))
            if C is None:
                C = -R.T @ t

            cam = xyz @ R.T + t  # (N, 3)
            in_front = cam[:, 2] > 1e-6
            if not np.any(in_front):
                continue
            proj = (K @ cam.T).T  # (N, 3)
            z_safe = np.where(np.abs(proj[:, 2]) > 1e-9, proj[:, 2], 1.0)
            u = proj[:, 0] / z_safe
            v = proj[:, 1] / z_safe
            in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            view = C[None, :] - xyz  # (N, 3) point -> camera
            facing = (normals * view).sum(axis=1) > 0.0
            in_fov_any |= in_front & in_bounds & facing

        return point_ids[in_fov_any]

    def get_frame_info(self, frame_id: int) -> dict[str, Any]:
        """
        Return frame metadata and per-image info. Result is cached per frame_id; do not mutate
        the returned dict or nested structures.
        """
        cache = self._frame_info_cache
        if frame_id in cache:
            return cache[frame_id]
        with self._frame_info_lock:
            if frame_id in cache:
                return cache[frame_id]
            info = self._get_frame_info(frame_id)
            cache[frame_id] = info
            return info

    def _get_frame_info(self, frame_id: int) -> dict[str, Any]:
        """
        Returns the frame information for a given frame id.
        Args:
            frame_id: ID of the frame to process
        Returns:
            dict: frame information containing:
                - keyframe_path: path to the keyframe image
                - keyframe_name: name of the keyframe image
                - rig_id: ID of the rig
                - frame_id: ID of the frame
                - image_ids: list of image IDs in the frame
                - point_ids: list of point IDs in the frame
                - image_infos: dictionary of image information
                - sensor_mapping: dictionary of sensor mapping
                - R: rotation matrix from world to camera coordinates
                - t: translation vector from world to camera coordinates
                - c: camera center in world coordinates
        """
        if frame_id not in self.recon.frames:
            raise ValueError(f"Frame ID {frame_id} not found")

        frame = self.recon.frames[frame_id]
        if frame is None:
            raise ValueError(f"Frame {frame_id} not found")

        # Extract image IDs from frame data
        frame_images = [(data.id, data.sensor_id.id) for data in frame.data_ids]
        frame_images.sort(key=lambda x: x[1])

        image_ids = []
        sensor_mapping = {}
        image_infos = {}
        point_ids = []

        rig_from_world = cast(pycolmap.Rigid3d | None, frame.rig_from_world)
        if rig_from_world is None:
            raise ValueError(f"Rig from world is not available for frame {frame_id}")

        R = rig_from_world.rotation.matrix()
        t = rig_from_world.translation

        for img_id, sensor_id in frame_images:
            image_ids.append(img_id)
            try:
                info = self.get_image_info(img_id)
                info.update({"sensor_id": sensor_id})
                image_infos[img_id] = info
                point_ids.extend(info["point_ids"])
                sensor_mapping[sensor_id] = img_id

            except ValueError:
                logger.warning("Image %d in Frame %d not found in images", img_id, frame_id)

        keyframe_path = None
        keyframe_name = ""
        if len(image_infos) == 6 and self.panorama_folder is not None:  # assuming cubemap images
            first_image_name = image_infos[image_ids[5]]["image_name"]
            keyframe_name = first_image_name.split("/")[1]
            keyframe_path = self.workfolder / self.panorama_folder / keyframe_name
        else:
            first_image_name = image_infos[image_ids[0]]["image_name"]
            keyframe_name = first_image_name.split("/")[1]
            keyframe_path = image_infos[image_ids[0]]["image_path"]

        return {
            "keyframe_path": keyframe_path,
            "keyframe_name": keyframe_name.split(".")[0],
            "rig_id": frame.rig_id,
            "frame_id": frame_id,
            "image_ids": image_ids,  # sorted by the sensor id
            "point_ids": point_ids,
            "image_infos": image_infos,
            "sensor_mapping": sensor_mapping,  # stores the order of images in the rig
            "R": R,  # rotation matrix from world to camera coordinates
            "t": t,  # translation vector from world to camera coordinates
            "c": -R.T @ t,
        }

    def get_joint_points(self, frame_id1: int, frame_id2: int) -> list[int]:
        """
        Returns the joint point ids of the two frames.
        Args:
            frame_id1: ID of the first frame
            frame_id2: ID of the second frame
        Returns:
            list of joint point ids
        """
        return list(set(self.get_frame_point_ids(frame_id1)).intersection(self.get_frame_point_ids(frame_id2)))

    def get_joint_points_any(self, frame_id1: int, frame_ids: list[int]) -> list[int]:
        """
        Returns the joint points of a single frame with the other frames ie if a point is in frame_id1 and any of the other frames, it is returned.
        Args:
            frame_id1: ID of the frame to process
            frame_ids: list of other frame IDs to compare with
        Returns:
            list of joint point ids (unique)
        """
        point_ids1 = set(self.get_frame_point_ids(frame_id1))
        set_point_ids = set()

        for frame_id in frame_ids:
            set_point_ids.update(point_ids1.intersection(self.get_frame_point_ids(frame_id)))

        return list(set_point_ids)

    def compute_scene_bounding_box(self, nb_neighbors: int = 20, std_ratio: float = 2.0) -> None:
        """
        Computes the axis-aligned bounding box of the scene points.
        Args:
            nb_neighbors: Number of neighbors for the KNN filter
            std_ratio: Standard deviation ratio for the KNN filter
        Sets ``self._scene_bbox`` to a :class:`SceneBoundingBox` with axis-aligned
        ``min`` / ``max``, ``center``, and diagonal ``extent`` (L2 norm).
        """

        inf_box = SceneBoundingBox(
            min=np.array([float("-inf"), float("-inf"), float("-inf")]),
            max=np.array([float("inf"), float("inf"), float("inf")]),
            center=np.array([0, 0, 0]),
            extent=float("inf"),
        )

        if len(self.active_point_ids) == 0:
            logger.warning("No active points — cannot compute scene bounding box. Will use infinite bounding box.")
            self._scene_bbox = inf_box
            return

        inl, knn_kept_ = filter_knn_distance_outliers(
            self._active_xyz,
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio,
        )
        if len(inl) <= 1:
            logger.warning(
                "Less than 2 inliers found — cannot compute scene bounding box. Will use infinite bounding box."
            )
            self._scene_bbox = inf_box
            return

        min_b = inl.min(axis=0)
        max_b = inl.max(axis=0)
        self._scene_bbox = SceneBoundingBox(
            min=min_b,
            max=max_b,
            center=(min_b + max_b) / 2.0,
            extent=float(np.linalg.norm(max_b - min_b)),
        )
        logger.info("Scene bounding box: %s", self._scene_bbox)

    def are_in_scene_bounding_box(self, pts: np.ndarray) -> np.ndarray:
        """Return whether each row lies in the axis-aligned ``self._scene_bbox`` (with small ``eps`` slack).
        ``self._scene_bbox`` is set by ``compute_scene_bounding_box`` when that succeeds.
        Args:
            pts: Array of shape ``(N, 3)``.

        Returns:
            Boolean array of shape ``(N,)``.
        """
        p = np.asarray(pts, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("are_in_scene_bounding_box expects pts of shape (N, 3), got %s" % (p.shape,))

        if self._scene_bbox is None or self._scene_bbox.extent == float("inf"):
            logger.warning("Scene bounding box is not available. Will use infinite bounding box.")
            return np.ones(pts.shape[0], dtype=bool)

        min_b = np.asarray(self._scene_bbox.min, dtype=np.float64)
        max_b = np.asarray(self._scene_bbox.max, dtype=np.float64)
        extent = self._scene_bbox.extent
        eps = max(1e-9 * max(extent, 1.0), 1e-12)
        return cast(np.ndarray, np.all((p >= min_b - eps) & (p <= max_b + eps), axis=1))

    def find_neighbor_frames(self, frame_id: int, min_points: int = 10) -> list[int]:
        """
        Finds neighbor frames for a given frame based on shared 3D points.
        Args:
            frame_id: ID of the frame to process
            min_points: Minimum number of shared points to consider an image similar
        Returns:
            list of neighbor frame IDs
        """

        all_fids = self.frame_ids()
        base_set = set(self.get_frame_point_ids(frame_id))
        shared_point_counts: list[tuple[int, int]] = []

        for fid in all_fids:
            if fid == frame_id:
                continue
            n_shared_points = len(base_set.intersection(self.get_frame_point_ids(fid)))
            if n_shared_points >= min_points:
                shared_point_counts.append((fid, n_shared_points))
        shared_point_counts.sort(key=lambda x: x[1], reverse=True)
        return [fid for fid, _ in shared_point_counts]

    def render_points(self, image_id: int, target_size: int = 1024) -> np.ndarray | None:
        image_info = self.get_image_info(image_id)
        point_ids = image_info["point_ids"]

        if len(point_ids) == 0:
            logger.warning("No points found for image %d", image_id)
            return None

        img = cv2.imread(str(image_info["image_path"]))
        if img is None:
            raise FileNotFoundError(f"Image {image_id} not found: {image_info['image_path']}")

        max_dim = max(img.shape[0], img.shape[1])
        target_width = int(target_size * img.shape[1] / max_dim)
        target_height = int(target_size * img.shape[0] / max_dim)

        if target_width != img.shape[1] or target_height != img.shape[0]:
            img = cv2.resize(img, (target_width, target_height))

        K = image_info["K"]
        # scale K for the target size
        scale_factor = target_size / max_dim
        K_scaled = K.copy()
        K_scaled[0, 0] *= scale_factor
        K_scaled[1, 1] *= scale_factor
        K_scaled[0, 2] *= scale_factor
        K_scaled[1, 2] *= scale_factor

        points_xyz_array = self.get_points3d_xyz(point_ids)
        dist_params = image_info["distortion_params"]

        # project points using K R t
        rvec = cv2.Rodrigues(image_info["R"])[0]
        tvec = image_info["t"]
        points_uv = cv2.projectPoints(points_xyz_array, rvec, tvec, K_scaled, dist_params)[0]

        points_uv = points_uv.reshape(-1, 2)
        points_uv = points_uv.astype(np.int32)
        points_uv = points_uv[points_uv[:, 0] >= 0]
        points_uv = points_uv[points_uv[:, 0] < target_width]
        points_uv = points_uv[points_uv[:, 1] >= 0]
        points_uv = points_uv[points_uv[:, 1] < target_height]

        # draw points on the image
        for uv in points_uv:
            cv2.circle(img, (uv[0], uv[1]), 5, (0, 0, 255), -1)

        return cast(np.ndarray, img)

    def save_point_cloud(self, output_path: Path | str, axis_scale: float | None = None) -> None:
        # 1. Points 3D
        xyzs = []
        rgbs = []

        for pid in self.active_point_ids:
            p3d = self.recon.points3D[pid]
            xyzs.append(p3d.xyz)
            rgbs.append(p3d.color)

        if len(xyzs) == 0:
            logger.warning("No points found")
            return

        # Compute scene scale if axis_scale is not provided
        if axis_scale is None:
            if self._scene_bbox is None:
                logger.warning("Scene bounding box is not available. Computing it...")
                self.compute_scene_bounding_box()
            assert self._scene_bbox is not None
            if self._scene_bbox.extent == float("inf"):
                logger.warning("Scene bounding box is infinite. Will use axis scale of 10.")
                axis_scale = 10
            else:
                axis_scale = np.clip(self._scene_bbox.extent * 0.01, 0.5, 10)

        self._write_ply_points(output_path, np.array(xyzs), np.array(rgbs))
        logger.info("Saved point cloud to %s [axis_scale=%f]", output_path, axis_scale)

        # 2. Cameras (Axes)
        vertices = []
        vertex_colors = []

        # Iterate over frames and draw only the first camera of each frame
        if self.recon.num_frames() > 0:
            for frame_id in self.recon.frames:
                try:
                    frame_calib = self.get_frame_info(frame_id)
                    image_ids = frame_calib["image_ids"]

                    if not image_ids:
                        continue

                    for img_id in image_ids:
                        image_info = frame_calib["image_infos"][img_id]
                        v, c = self._draw_camera(image_info, axis_scale)
                        vertices.extend(v)
                        vertex_colors.extend(c)

                except Exception as e:
                    logger.error("Error processing frame %d: %s", frame_id, e)

        else:
            # Fallback if no frames: draw all images
            for image_id, image in self.recon.images.items():
                image_info = self.get_image_info(image_id)
                v, c = self._draw_camera(image_info, axis_scale)
                vertices.extend(v)
                vertex_colors.extend(c)

        base, ext = os.path.splitext(output_path)
        cam_path = f"{base}_cameras{ext}"

        if vertices:
            # Reusing _write_ply_points since we are just saving points now
            self._write_ply_points(cam_path, np.array(vertices), np.array(vertex_colors))
            logger.info("Saved camera axes points to %s", cam_path)

    def _draw_camera(self, image_info: dict[str, Any], axis_scale: float) -> tuple[list[np.ndarray], list[list[int]]]:
        vertices = []
        vertex_colors = []
        N = 10

        center = image_info["c"]
        R = image_info["R"]

        # Center point (White)
        vertices.append(center)
        vertex_colors.append([255, 255, 255])

        x_axis = R[0, :]
        y_axis = R[1, :]
        z_axis = R[2, :]

        for i in range(1, N + 1):
            scale = (i / N) * axis_scale

            # X axis (Red)
            vertices.append(center + x_axis * scale)
            vertex_colors.append([255, 0, 0])

            # Y axis (Green)
            vertices.append(center + y_axis * scale)
            vertex_colors.append([0, 255, 0])

            # Z axis (Blue)
            vertices.append(center + z_axis * scale)
            vertex_colors.append([0, 0, 255])

        return vertices, vertex_colors

    def _write_ply_points(self, path: Path | str, points: np.ndarray, colors: np.ndarray) -> None:
        with open(path, "w") as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            for i in range(len(points)):
                p = points[i]
                c = colors[i]
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")

    def transfer_to_face_mask(
        self,
        image_info: dict[str, Any],
        face_mask: np.ndarray,
        frame_info: dict[str, Any],
        eq_mask: np.ndarray,
        spot_width: int = 3,
    ) -> None:
        """
        Transfer the face mask from the cubemap image to the equirectangular image. Operates over 0's of the face_mask and sets the corresponding 0's of the eq_mask.
        Args:
            image_info: dict of the image info
            face_mask: mask for the face of the cubemap image
            eq_mask: mask for the equirectangular image
            spot_width: Width of the spot to transfer the mask from the cubemap image to the equirectangular image
        """

        K = image_info["K"]
        R = image_info["R"]

        # uv coordinates for face_mask > 0:
        uv_coords = np.where(face_mask == 0)
        if len(uv_coords[0]) == 0:
            return
        # convert uv coordinates to rays in camera coordinates using K and R t
        K_inv = np.linalg.inv(K)
        rays_in_cam = K_inv @ np.stack([uv_coords[1], uv_coords[0], np.ones_like(uv_coords[0])], axis=0)
        rays_in_cam = rays_in_cam / np.linalg.norm(rays_in_cam, axis=0)
        rays_in_cam = rays_in_cam.T

        rays = rays_in_cam @ R @ frame_info["R"].T

        eq_height, eq_width = eq_mask.shape
        uv = spherical_img_from_cam((eq_width, eq_width // 2), rays)
        uv = uv.astype(np.int32)
        mask = (
            (uv[:, 0] >= spot_width)
            & (uv[:, 0] < eq_width - spot_width)
            & (uv[:, 1] >= spot_width)
            & (uv[:, 1] < eq_height - spot_width)
        )
        uv = uv[mask]

        for u, v in uv:
            eq_mask[v - spot_width : v + spot_width, u - spot_width : u + spot_width] = 0

    def get_spherical_mask_from_cubemap(self, frame_id: int, eq_width: int, spot_width: int = 3) -> np.ndarray:
        """
        Get the mask of the spherical image from the frame's cameras. The cubemap images are stored in the frame's image_ids.
        Args:
            frame_id: ID of the frame to process
            eq_width: Width of the equirectangular image (height = width / 2)
            spot_width: Width of the spot to transfer the mask from the cubemap image to the equirectangular image
        Returns:
            mask: (H, W) mask of the spherical image
        """

        if self.pano_face_mask_folder is None:
            raise ValueError("Pano face mask folder not found")

        frame_info = self.get_frame_info(frame_id)
        image_ids = frame_info["image_ids"]
        if len(image_ids) != 6:
            raise ValueError(f"Frame {frame_id} has {len(image_ids)} images, expected 6")

        eq_mask = np.ones((eq_width // 2, eq_width), dtype=np.uint8) * 255
        for img_id in image_ids:
            image_info = frame_info["image_infos"][img_id]
            face_mask_path = self.pano_face_mask_folder / f"{image_info['image_name']}.png"
            face_mask = cv2.imread(str(face_mask_path), cv2.IMREAD_GRAYSCALE)
            if face_mask is None:
                raise ValueError(f"Failed to read face mask from {face_mask_path}")

            # face_mask is a mask for the face of the cubemap image
            # we need to convert it to a mask for the equirectangular image
            self.transfer_to_face_mask(image_info, face_mask, frame_info, eq_mask, spot_width)

        return eq_mask

    def spherical_frame_depth_samples(self, frame_id: int, eq_width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate depth samples for a spherical image from the frame's cameras.
        Args:
            frame_id: ID of the frame to process
            eq_width: Width of the equirectangular image (height = width / 2)
        Returns:
            depth_samples: Nx3 -> array[(u, v, depth)] samples in the equirectangular image
            sensor_ids: array of sensor IDs corresponding to each depth sample
        """

        frame_info = self.get_frame_info(frame_id)
        image_ids = frame_info["image_ids"]
        if len(image_ids) != 6:
            raise ValueError(f"Frame {frame_id} has {len(image_ids)} images, expected 6")

        R = frame_info["R"]
        t = frame_info["t"]

        depth_samples_parts: list[np.ndarray] = []
        sample_ids_parts: list[np.ndarray] = []

        all_points_in_frame_list: list[np.ndarray] = []

        sensor_mapping = frame_info["sensor_mapping"]
        for sensor_id, img_id in sensor_mapping.items():
            image_info = self.get_image_info(img_id)
            point_ids = image_info["point_ids"]
            if len(point_ids) == 0:
                continue
            points_xyz = self.get_points3d_xyz(point_ids)
            points_in_frame = points_xyz @ R.T + t  # [N, 3] world to camera coordinates
            all_points_in_frame_list.extend(points_in_frame)
            uv = spherical_img_from_cam((eq_width, eq_width // 2), points_in_frame)
            depth = np.linalg.norm(points_in_frame, axis=1)

            samples = np.column_stack((uv, depth))
            depth_samples_parts.append(samples)
            sample_ids_parts.append(np.full(samples.shape[0], sensor_id, dtype=int))

        all_points_in_frame = np.array(all_points_in_frame_list)

        if depth_samples_parts:
            depth_samples = np.concatenate(depth_samples_parts, axis=0)
            sample_ids = np.concatenate(sample_ids_parts, axis=0)
        else:
            depth_samples = np.empty((0, 3))
            sample_ids = np.empty((0,), dtype=int)

        return depth_samples, sample_ids, all_points_in_frame

    def perspective_frame_depth_samples(
        self, frame_id: int, image_id: int, dmap_width: int, dmap_height: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return pixel-depth samples and world-space positions for SfM points visible in a pinhole image.

        Projects each tracked 3D point through the given image's K, R, t (scaled to the target
        depth-map resolution).  Only points in front of the camera and inside the pixel grid are
        returned.

        Args:
            frame_id: frame to query (used to fetch frame_info)
            image_id: which image inside the frame to process
            dmap_width: width of the target depth map
            dmap_height: height of the target depth map
        Returns:
            uvd: (N, 3) array of (u, v, z_depth) in the depth map grid
            world_pts: (N, 3) world-space 3D positions, aligned row-for-row with uvd
        """
        frame_info = self.get_frame_info(frame_id)
        image_infos: dict = frame_info["image_infos"]
        if image_id not in image_infos:
            raise ValueError("image_id %d not found in frame %d image_infos" % (image_id, frame_id))
        image_info: dict = image_infos[image_id]

        point_ids: list[int] = image_info["point_ids"]
        if not point_ids:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

        world_pts = self.get_points3d_xyz(point_ids)
        R = np.asarray(image_info["R"], dtype=np.float64)
        t = np.asarray(image_info["t"], dtype=np.float64)
        cam_pts = world_pts @ R.T + t  # (N, 3) camera-space

        front = cam_pts[:, 2] > 0
        cam_pts = cam_pts[front]
        world_pts = world_pts[front]
        if cam_pts.size == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

        calib_w = int(image_info["width"])
        calib_h = int(image_info["height"])
        K = np.asarray(image_info["K"], dtype=np.float64)
        sx = dmap_width / calib_w
        sy = dmap_height / calib_h
        fx = K[0, 0] * sx
        fy = K[1, 1] * sy
        cx = K[0, 2] * sx
        cy = K[1, 2] * sy

        u = fx * cam_pts[:, 0] / cam_pts[:, 2] + cx
        v = fy * cam_pts[:, 1] / cam_pts[:, 2] + cy
        z = cam_pts[:, 2]

        valid = (u >= 0) & (u < dmap_width) & (v >= 0) & (v < dmap_height)
        uvd = np.column_stack([u[valid], v[valid], z[valid]])
        return uvd, world_pts[valid]

    def get_frame_depth_samples(
        self, fid: int, projection: DepthProjection, w: int, h: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (uvd, world_pts) of SfM tracked points visible in the frame.

        Equirect: ``spherical_frame_depth_samples`` (radial depth).
        Pinhole : ``perspective_frame_depth_samples`` for the sole image (z-depth).
        """
        if projection == DepthProjection.EQUIRECTANGULAR:
            uvd, _ids, world_pts = self.spherical_frame_depth_samples(fid, w)
            return np.asarray(uvd), np.asarray(world_pts)
        frame_info = self.get_frame_info(fid)
        infos = frame_info.get("image_infos")
        if not isinstance(infos, dict) or len(infos) != 1:
            raise ValueError("pinhole projection requires frame_info['image_infos'] to contain exactly one entry")
        image_id = next(iter(infos.keys()))
        return self.perspective_frame_depth_samples(fid, image_id, w, h)

    def render_spherical_frame(self, frame_id: int, eq_image: np.ndarray) -> np.ndarray | None:
        eq_width = eq_image.shape[1]
        depth_samples, sample_ids, _ = self.spherical_frame_depth_samples(frame_id, eq_width)

        keys = sorted(list(set(sample_ids)))

        colors = {
            sensor_id: color
            for sensor_id, color in zip(
                sorted(keys), [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255]]
            )
        }

        for ds, sensor_id in zip(depth_samples, sample_ids):
            u = int(ds[0])
            v = int(ds[1])
            cv2.circle(eq_image, (u, v), 5, colors[sensor_id], -1)

        return eq_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workfolder", "-w", type=Path, default="data")
    parser.add_argument("--model-folder", "-m", type=Path, default="sparse")
    parser.add_argument("--panorama-folder", "-p", type=Path, default="keyframes")
    parser.add_argument("--n-min-tracks", type=int, default=3)
    parser.add_argument("--output-folder", type=Path, default="output", help="Output folder relative to the model path")
    parser.add_argument("--frame-idx", "-fx", type=int, default=0, help="Frame index to process")
    parser.add_argument(
        "--metric-scale",
        type=float,
        default=1.0,
        help="Uniform scale applied to COLMAP world geometry (3D points and poses). Default: 1.0.",
    )

    args = parser.parse_args()

    workfolder = Path(args.workfolder).resolve()
    output_folder = workfolder / args.output_folder
    output_folder.mkdir(parents=True, exist_ok=True)

    model_path = args.model_folder
    panorama_folder = args.panorama_folder

    ci = ColmapInterface(
        workfolder,
        model_path=model_path,
        image_folder=Path("images_cubemap"),
        panorama_folder=panorama_folder,
        n_min_tracks=args.n_min_tracks,
        metric_scale=args.metric_scale,
    )

    print(f"Info: {ci.get_info()}")

    # Save point cloud
    print(f"Saving point cloud to {output_folder / 'reconstruction.ply'}")
    ci.save_point_cloud(output_folder / "reconstruction.ply")

    frame_ids = sorted(ci.frame_ids())
    if len(frame_ids) == 0:
        print("No frames found")
        return

    # get frame info for frame_idx
    frame_id = frame_ids[args.frame_idx]
    frame_info = ci.get_frame_info(frame_id)
    print(f"Frame info for frame {frame_id}:")
    print(f"  Keyframe path: {frame_info['keyframe_path']}")
    print(f"  Rig ID: {frame_info['rig_id']}")
    print(f"  Num images: {len(frame_info['image_ids'])}")

    keyframe_path = frame_info["keyframe_path"]
    if not keyframe_path.exists():
        print(f"No keyframe path found for frame {frame_id}: {keyframe_path}")
        return
    neighbor_frame_ids = ci.find_neighbor_frames(frame_id, min_points=10)
    for neighbor_frame_id in neighbor_frame_ids:
        neighbor_frame_info = ci.get_frame_info(neighbor_frame_id)
        print(
            f"  Neighbor frame {neighbor_frame_id}: path: {neighbor_frame_info['keyframe_path'].name} : {len(neighbor_frame_info['point_ids'])} points"
        )

    print(f"Neighbor frame IDs: {neighbor_frame_ids}")


def compute_processing_order(ci: ColmapInterface) -> list[int]:
    """
    Compute the processing order of the frames using the most connected frames first and then
    adding new frames by the number of shared points with the most connected frames. This is implemented
    as a greedy algorithm.
    """

    # initialially generate a list of all frame ids with the number of visible points in each frame
    frame_ids = ci.frame_ids()

    frame_points = [[fid, len(ci.get_frame_point_ids(fid))] for fid in frame_ids]
    frame_points = sorted(frame_points, key=lambda x: x[1], reverse=True)

    frame_order = []
    point_th = frame_points[0][1] * 0.9

    # insert frames that have a similar number of points with the first frame into the frame_order array
    for frame_id, num_points in frame_points:
        if num_points > point_th:
            frame_order.append(frame_id)
        else:
            break

    remaining_frame_ids = [fid for fid in frame_ids if fid not in frame_order]

    # cache the joint point counts between frames to avoid recomputing them
    frame_to_frame_counts: dict[int, dict[int, int]] = {}
    pairs = []
    for fid1 in frame_ids:
        frame_to_frame_counts[fid1] = {}
        for fid2 in frame_ids:
            if fid2 <= fid1:
                continue
            pairs.append((fid1, fid2))

    def _get_joint_points(frame_pair: tuple[int, int]) -> None:
        fid1, fid2 = frame_pair
        frame_to_frame_counts[fid1][fid2] = len(ci.get_joint_points(fid1, fid2))
        frame_to_frame_counts[fid2][fid1] = frame_to_frame_counts[fid1][fid2]

    parallel_executor = ParallelExecutor()
    parallel_executor.run_in_parallel_no_return(
        _get_joint_points, item_list=pairs, progress_desc="Computing joint point counts"
    )

    # now iterate over the frame points and add new frames by the number of shared points with the most connected frames
    while len(remaining_frame_ids) > 0:
        if len(remaining_frame_ids) < 5:
            frame_order.extend(remaining_frame_ids)
            break

        # compute the joint point counts with the frames already added to the frame_order array
        joint_point_counts = [
            [fid, sum(frame_to_frame_counts[fid][other_fid] for other_fid in frame_order)]
            for fid in remaining_frame_ids
        ]
        joint_point_counts = sorted(joint_point_counts, key=lambda x: x[1], reverse=True)

        # add the frame with the most shared points to the frame_order array
        point_count_th = joint_point_counts[0][1] * 0.9
        for fid, point_count in joint_point_counts:
            if point_count > point_count_th:
                frame_order.append(fid)
                remaining_frame_ids.remove(fid)
            else:
                break

    return frame_order


def pycolmap_image_to_pose(image: Any) -> tuple[list[list[float]], list[float]]:
    """
    Extract rotation matrix and camera center from pycolmap Image object.

    Args:
        image: pycolmap.Image object

    Returns:
        tuple: (R, C) where R is 3x3 rotation matrix and C is camera center
    """
    # Get the camera-from-world transform (method call in pycolmap 3.x)
    cam_from_world = image.cam_from_world()

    # Get rotation matrix
    R = cam_from_world.rotation.matrix()

    # Get camera center (projection center in world coordinates)
    C = image.projection_center()

    return R.tolist(), C.tolist()


def build_scene_data(reconstruction: Any, verbose: bool = False) -> dict[str, Any]:
    """
    Build scene_data dictionary from pycolmap Reconstruction object.

    This creates the scene_data structure used by SceneInterface.save().

    Args:
        reconstruction: pycolmap.Reconstruction object
        verbose: print progress information

    Returns:
        dict: scene_data dictionary compatible with SceneInterface.save()
    """
    # Each COLMAP camera becomes a platform with one camera
    # Each COLMAP image becomes an image with its own pose

    # Map COLMAP camera_id to platform index
    camera_to_platform: dict[int, int] = {}
    platforms: list[dict[str, Any]] = []

    for camera_id, camera in sorted(reconstruction.cameras.items()):
        platform_idx = len(platforms)
        camera_to_platform[camera_id] = platform_idx

        K = camera.calibration_matrix().tolist()

        # Create camera entry for the platform
        camera_entry = {
            "name": f"camera_{camera_id}",
            "bandName": "",
            "width": camera.width,
            "height": camera.height,
            "K": K,
            "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # Identity (camera body frame)
            "C": [0.0, 0.0, 0.0],  # No offset in camera body frame
        }

        platform = {
            "name": f"platform_{camera_id}",
            "cameras": [camera_entry],
            "poses": [],  # Poses will be added when processing images
        }

        platforms.append(platform)

    if verbose:
        print(f"Created {len(platforms)} platforms from {len(reconstruction.cameras)} cameras")

    # Map COLMAP image_id to MVS image index and pose index
    colmap_to_mvs_image: dict[int, int] = {}
    images: list[dict[str, Any]] = []

    # Group images by their camera/platform to assign pose indices
    platform_pose_counts: dict[int, int] = defaultdict(int)

    for image_id, image in sorted(reconstruction.images.items()):
        camera_id = image.camera_id
        platform_idx = camera_to_platform[camera_id]

        # Extract pose (rotation and camera center)
        R, C = pycolmap_image_to_pose(image)

        # Add pose to the platform
        pose = {"R": R, "C": C}
        pose_idx = platform_pose_counts[platform_idx]
        platforms[platform_idx]["poses"].append(pose)
        platform_pose_counts[platform_idx] += 1

        mvs_image_idx = len(images)
        colmap_to_mvs_image[image_id] = mvs_image_idx

        image_entry = {
            "name": image.name,
            "maskName": "",
            "platformID": platform_idx,
            "cameraID": 0,  # Each platform has only one camera
            "poseID": pose_idx,
            "ID": mvs_image_idx,
            "minDepth": 0.0,
            "avgDepth": 0.0,
            "maxDepth": 0.0,
            "viewScores": [],
        }

        images.append(image_entry)

    if verbose:
        print(f"Created {len(images)} images from COLMAP reconstruction")

    # Build vertices from 3D points
    vertices = []
    vertices_color = []

    for _point3d_id, point3d in sorted(reconstruction.points3D.items()):
        # Build views list from track
        views = []
        for track_elem in point3d.track.elements:
            image_id = track_elem.image_id
            if image_id in colmap_to_mvs_image:
                mvs_image_id = colmap_to_mvs_image[image_id]
                views.append({"imageID": mvs_image_id, "confidence": 1.0})

        xyz = point3d.xyz.tolist()
        vertex = {"X": xyz, "views": views}

        # Convert RGB to BGR for MVS format
        rgb = point3d.color.tolist()
        color = {"c": [rgb[2], rgb[1], rgb[0]]}  # BGR

        vertices.append(vertex)
        vertices_color.append(color)

    if verbose:
        print(f"Created {len(vertices)} 3D points")

    # Build scene_data
    scene_data = {
        "platforms": platforms,
        "images": images,
        "vertices": vertices,
        "verticesNormal": [],  # No normals from COLMAP
        "verticesColor": vertices_color,
        "lines": [],
        "linesNormal": [],
        "linesColor": [],
        "transform": [],  # No transform
        "obb": {},  # No OBB
    }

    return scene_data


def filter_knn_distance_outliers(
    points: np.ndarray, nb_neighbors: int = 20, std_ratio: float = 2.0
) -> tuple[np.ndarray, int]:
    """Drop points that are far from the bulk cloud in a k-NN sense.

    For each point, the feature is the mean distance to its ``k`` nearest
    neighbors (excluding itself). Outliers are those whose feature exceeds
    ``median + std_ratio * (1.4826 * MAD)`` over all points. That trims only
    spatially isolated samples instead of a fixed percentile per axis.

    Args:
        points: (N, 3) array.
        nb_neighbors: Number of neighbors ``k`` (capped at ``N - 1``).
        std_ratio: Sensitivity; larger keeps more points. Values ``>= 1e8``
            disable filtering (all points kept).

    Returns:
        inliers: (K, 3) subset.
        kept_count: K.
    """
    n = points.shape[0]
    if n == 0:
        return points, 0
    if std_ratio >= 1e8:
        return points, n

    k = int(min(nb_neighbors, n - 1))
    if k < 1:
        return points, n

    tree = cKDTree(points)
    dists, _ = tree.query(points, k=k + 1)
    knn = dists[:, 1:]
    avg_dist = np.mean(knn, axis=1)

    med = np.median(avg_dist)
    mad = np.median(np.abs(avg_dist - med))
    if mad <= 1e-15 * (med + 1.0):
        return points, n
    sigma = 1.4826 * mad
    thresh = med + float(std_ratio) * sigma
    mask = avg_dist <= thresh
    kept = int(np.count_nonzero(mask))
    if kept < 4:
        return points, n
    return points[mask], kept


if __name__ == "__main__":
    main()
