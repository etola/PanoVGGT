from importlib import util
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
import json

import cv2  # type: ignore[import-not-found]
import numpy as np
from plyfile import PlyData, PlyElement  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from . import colmap_interface as colmap_interface
else:
    try:
        from . import colmap_interface
    except ImportError:  # Allow running as a script without package context
        import colmap_interface

logger = logging.getLogger(__name__)

# Canonical definition lives in colmap_interface (alongside projection helpers).
DepthProjection = colmap_interface.DepthProjection


def _sole_pinhole_image_info(frame_info: dict[str, Any]) -> dict[str, Any]:
    infos = frame_info.get("image_infos")
    if not isinstance(infos, dict) or len(infos) != 1:
        raise ValueError(
            'pinhole projection requires frame_info["image_infos"] to contain exactly one entry, '
            f"got {type(infos).__name__} with len {len(infos) if isinstance(infos, dict) else 'n/a'}"
        )
    return next(iter(infos.values()))


def _scale_K_for_dmap(K: np.ndarray, calib_w: int, calib_h: int, dmap_w: int, dmap_h: int) -> np.ndarray:
    if calib_w <= 0 or calib_h <= 0 or dmap_w <= 0 or dmap_h <= 0:
        raise ValueError(f"Invalid dimensions calib=({calib_w}, {calib_h}) dmap=({dmap_w}, {dmap_h})")
    sx = dmap_w / float(calib_w)
    sy = dmap_h / float(calib_h)
    if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0 and sy > 0):
        raise ValueError(f"Non-finite or non-positive scale factors sx={sx}, sy={sy}")
    S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return S @ np.asarray(K, dtype=np.float64)


def load_json(filename: Path, default: dict | None = None) -> dict | None:
    if filename.exists():
        with open(str(filename), "r", encoding="utf-8") as f:
            return cast(dict, json.load(f))
    return cast(dict | None, default)


def _json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def save_json(data: dict, filename: Path) -> None:
    with open(str(filename), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=_json_default)


def load_image(img_path: Path, width: int, height: int) -> np.ndarray | None:
    if not img_path.exists():
        logger.warning("Image not found: %s", img_path)
        return None
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        logger.warning("Cannot read image: %s", img_path)
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_input = cv2.resize(img_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    return cast(np.ndarray, img_input)


def depth_map_to_cam_points(
    depth_map: np.ndarray,
    projection: DepthProjection,
    frame_info: dict[str, Any],
) -> np.ndarray:
    """
    Convert depth map to camera-frame 3D points.

    Args:
        depth_map: (H, W) depth map (z-depth for pinhole; same units as spherical path).
        projection: :class:`DepthProjection` value.
        frame_info: Frame metadata. For ``pinhole``, must contain exactly one ``image_infos``
            entry; ``K`` and calibration ``width``/``height`` are used (scaled to ``depth_map``
            resolution). Unused for equirectangular unprojection.

    Returns:
        camera_points: (H, W, 3) array of camera points
    """
    h, w = depth_map.shape
    if projection == DepthProjection.EQUIRECTANGULAR:
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        uvd_full = np.dstack([u, v, depth_map]).reshape(-1, 3)
        points_cam = colmap_interface.spherical_uvd_to_ray_in_cam(uvd_full, (w, h))
        return points_cam.reshape(h, w, 3)

    img = _sole_pinhole_image_info(frame_info)
    K = np.asarray(img["K"], dtype=np.float64)
    calib_w = int(img["width"])
    calib_h = int(img["height"])
    K_scaled = _scale_K_for_dmap(K, calib_w, calib_h, w, h)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    uvd_full = np.dstack([u, v, depth_map]).reshape(-1, 3)
    points_cam = colmap_interface.perspective_uvd_to_ray_in_cam(uvd_full, K_scaled)
    return points_cam.reshape(h, w, 3)


def depth_map_to_world_points(
    frame_info: dict[str, Any],
    depth_map: np.ndarray,
    projection: DepthProjection,
) -> np.ndarray:
    """
    Convert depth map to world points.

    For ``equirectangular``, uses rig ``frame_info["R"]`` and ``["t"]`` (same as before).
    For ``pinhole``, camera points are in the sole sensor's frame; world mapping uses
    that ``image_info``'s ``R`` and ``t``, not rig-level ``frame_info``.

    Args:
        frame_info: dict of the frame info
        depth_map: (H, W) depth map
        projection: :class:`DepthProjection` value.

    Returns:
        world_points: (H, W, 3) array of world points
    """
    cam_points = depth_map_to_cam_points(depth_map, projection, frame_info).reshape(-1, 3)
    h, w = depth_map.shape
    if projection == DepthProjection.EQUIRECTANGULAR:
        R = np.asarray(frame_info["R"])
        t = np.asarray(frame_info["t"])
    else:
        img = _sole_pinhole_image_info(frame_info)
        R = np.asarray(img["R"])
        t = np.asarray(img["t"])
    return cast(np.ndarray, ((cam_points - t) @ R).reshape(h, w, 3))


def depth_map_indices_to_world_points(
    frame_info: dict[str, Any],
    depth_map: np.ndarray,
    projection: DepthProjection,
    flat_indices: np.ndarray,
) -> np.ndarray:
    """World-frame 3D points for selected depth-map pixels (linear indices).

    Same ``R``/``t`` convention as :func:`depth_map_to_world_points` for the given
    ``projection`` (rig pose for equirectangular; sole ``image_info`` pose for pinhole),
    but only unprojects ``flat_indices`` instead of every pixel.
    """
    if flat_indices.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    h, w = depth_map.shape
    idx = np.asarray(flat_indices, dtype=np.intp)
    d = depth_map.ravel()[idx]
    u = (idx % w).astype(np.float64)
    v = (idx // w).astype(np.float64)
    uvd = np.column_stack([u, v, d.astype(np.float64, copy=False)])
    if projection == DepthProjection.EQUIRECTANGULAR:
        cam_points = colmap_interface.spherical_uvd_to_ray_in_cam(uvd, (w, h))
        R = np.asarray(frame_info["R"])
        t = np.asarray(frame_info["t"])
    else:
        img = _sole_pinhole_image_info(frame_info)
        K = np.asarray(img["K"], dtype=np.float64)
        calib_w = int(img["width"])
        calib_h = int(img["height"])
        K_scaled = _scale_K_for_dmap(K, calib_w, calib_h, w, h)
        cam_points = colmap_interface.perspective_uvd_to_ray_in_cam(uvd, K_scaled)
        R = np.asarray(img["R"])
        t = np.asarray(img["t"])
    return cast(np.ndarray, (cam_points - t) @ R)


def estimate_normal_map_gradient(
    frame_info: dict[str, Any],
    dmap: np.ndarray,
    projection: DepthProjection,
) -> np.ndarray:
    """
    Estimate the normal map for the given depth map using gradient estimation.

    Args:
        frame_info: frame info dictionary
        dmap: depth map
        projection: :class:`DepthProjection` value.

    Returns:
        normal map: (H, W, 3) array of normal vectors
    """
    h, w = dmap.shape

    if projection == DepthProjection.EQUIRECTANGULAR:
        if w != h * 2:
            raise ValueError(f"Expected equirectangular width to be twice height, got {w}x{h}")
        u_coords = np.arange(w, dtype=np.float32)
        v_coords = np.arange(h, dtype=np.float32)
        uu, vv = np.meshgrid(u_coords, v_coords)
        uvd = np.stack([uu, vv, np.ones_like(uu, dtype=np.float32)], axis=-1).reshape(-1, 3)
        rays = colmap_interface.spherical_uvd_to_ray_in_cam(uvd, (w, h)).reshape(h, w, 3)
        points = rays * dmap[..., None]
        du = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
        R_world = np.asarray(frame_info["R"], dtype=np.float32)
    else:
        img = _sole_pinhole_image_info(frame_info)
        K = np.asarray(img["K"], dtype=np.float64)
        calib_w = int(img["width"])
        calib_h = int(img["height"])
        K_scaled = _scale_K_for_dmap(K, calib_w, calib_h, w, h)
        u_coords = np.arange(w, dtype=np.float64)
        v_coords = np.arange(h, dtype=np.float64)
        uu, vv = np.meshgrid(u_coords, v_coords)
        uvd = np.stack([uu, vv, dmap.astype(np.float64)], axis=-1).reshape(-1, 3)
        points = colmap_interface.perspective_uvd_to_ray_in_cam(uvd, K_scaled).reshape(h, w, 3).astype(
            np.float32
        )
        du = np.empty_like(points)
        du[:, 1:-1] = points[:, 2:] - points[:, :-2]
        du[:, 0] = points[:, 1] - points[:, 0]
        du[:, -1] = points[:, -1] - points[:, -2]
        R_world = np.asarray(img["R"], dtype=np.float32)

    dv = np.empty_like(points)
    dv[1:-1] = points[2:] - points[:-2]
    dv[0] = points[1] - points[0]
    dv[-1] = points[-1] - points[-2]

    normals = np.cross(du, dv)
    norm = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = normals / np.maximum(norm, 1e-8)

    view = -points
    flip = np.sum(normals * view, axis=2) < 0
    normals[flip] *= -1.0

    normals_world = (normals @ R_world).astype(np.float32)

    valid = dmap > 0
    normals_world[~valid] = 0.0
    return cast(np.ndarray, normals_world)


def save_point_cloud(points: np.ndarray, colors: np.ndarray, normals: np.ndarray | None, filename: Path) -> None:
    points = points.reshape(-1, 3)
    colors = colors.reshape(-1, 3)
    if normals is not None:
        normals = normals.reshape(-1, 3)

    if normals is not None:
        vertex_data = np.empty(
            len(points),
            dtype=[
                ("x", "f4"),
                ("y", "f4"),
                ("z", "f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
                ("nx", "f4"),
                ("ny", "f4"),
                ("nz", "f4"),
            ],
        )
    else:
        vertex_data = np.empty(
            len(points),
            dtype=[
                ("x", "f4"),
                ("y", "f4"),
                ("z", "f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ],
        )

    vertex_data["x"] = points[:, 0]
    vertex_data["y"] = points[:, 1]
    vertex_data["z"] = points[:, 2]
    vertex_data["red"] = colors[:, 0]
    vertex_data["green"] = colors[:, 1]
    vertex_data["blue"] = colors[:, 2]
    if normals is not None:
        vertex_data["nx"] = normals[:, 0]
        vertex_data["ny"] = normals[:, 1]
        vertex_data["nz"] = normals[:, 2]
    vertex_element = PlyElement.describe(vertex_data, "vertex", comments=["point cloud"])
    PlyData([vertex_element], text=False).write(str(filename))


def filter_point_cloud(points: np.ndarray, colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Filter the point cloud by the density of the points.
    Args:
        points: (N, 3) array of points
        colors: (N, 3) array of colors
    """
    # if open3d is not installed, return the points and colors
    if not util.find_spec("open3d"):
        return points, colors
    import open3d as o3d  # type: ignore[import-untyped]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    # filter out points that are too sparse
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=32, std_ratio=1.6)
    return np.array(pcd.points), np.array(pcd.colors)


def world_points_to_uvd_in_spherical(world_points: np.ndarray, frame_info: dict, eq_width: int) -> np.ndarray:
    """
    Convert world points to uvd coordinates by projecting to the spherical image.
    Args:
        world_points: (N, 3) array of world points
        frame_info: dict of the frame info
    Returns:
        uvd: (N, 3) array of uvd coordinates
    """
    R = frame_info["R"]
    t = frame_info["t"]
    cam_points = (world_points @ R.T + t).reshape(-1, 3)
    depth = np.linalg.norm(cam_points, axis=1)
    uv = colmap_interface.spherical_img_from_cam((eq_width, eq_width // 2), cam_points)
    uvd = np.dstack([uv[:, 0], uv[:, 1], depth]).reshape(-1, 3)
    return uvd


def world_points_to_uvd_in_pinhole(
    world_points: np.ndarray,
    frame_info: dict[str, Any],
    image_size: tuple[int, int],
) -> np.ndarray:
    """Project world points to pinhole pixel coordinates and camera z-depth.

    Uses the sole ``image_info`` camera pose (same convention as
    :func:`depth_map_to_world_points` with ``DepthProjection.PINHOLE``) and intrinsics
    ``K`` scaled to ``image_size`` when it differs from calibration ``width``/``height``.

    Args:
        world_points: ``(N, 3)`` array of world points (rows).
        frame_info: Must contain exactly one ``image_infos`` entry.
        image_size: ``(width, height)`` of the target pixel grid (``depth_map.shape[1]``,
            ``depth_map.shape[0]``). Third channel ``Z`` matches
            :func:`colmap_interface.perspective_uvd_to_ray_in_cam` (z along camera axis).

    Returns:
        ``(N, 3)`` array ``[u, v, Z]``. ``u``/``v`` are ``NaN`` where the homogeneous
        divisor ``(K P)_z`` is non-positive (point on or behind the image plane).
    """
    wp = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    img = _sole_pinhole_image_info(frame_info)
    R = np.asarray(img["R"], dtype=np.float64)
    t = np.asarray(img["t"], dtype=np.float64).reshape(1, 3)
    cam_points = wp @ R.T + t
    calib_w = int(img["width"])
    calib_h = int(img["height"])
    w, h = int(image_size[0]), int(image_size[1])
    K = np.asarray(img["K"], dtype=np.float64)
    K_use = K if (w, h) == (calib_w, calib_h) else _scale_K_for_dmap(K, calib_w, calib_h, w, h)
    hp = K_use @ cam_points.T
    w_hom = hp[2]
    valid = w_hom > 1e-9
    u = np.where(valid, hp[0] / w_hom, np.nan)
    v = np.where(valid, hp[1] / w_hom, np.nan)
    z = cam_points[:, 2]
    return np.column_stack([u, v, z])
