#!/usr/bin/env python3
import argparse
import contextlib
import json
import logging
import time
from pathlib import Path
from collections.abc import Iterable
from collections.abc import Iterator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import cv2
import numpy as np
import open3d as o3d  # type: ignore[import-untyped]
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import model_validator

if TYPE_CHECKING:
    from . import colmap_interface as colmap_interface
    from . import utils as utils
    from .parallel_executor import ParallelExecutor
else:
    try:
        from . import colmap_interface
        from . import utils
        from .parallel_executor import ParallelExecutor
    except ImportError:  # Allow running as a script: python src/ml_utils/plane_clustering.py
        import colmap_interface
        import utils
        from parallel_executor import ParallelExecutor

logger = logging.getLogger(__name__)

# Canonical definition lives in colmap_interface (alongside projection helpers).
DepthProjection = colmap_interface.DepthProjection


class PlaneClusterConfig(BaseModel):
    dataset: Path
    dmap_folder: Path
    metric_scale: float = 1.0
    dmin: float = 0.1
    dmax: float = 100
    out_dir: Path
    ransac_iterations: int = 128
    dist_th: float = 0.05
    normal_angle_deg: float = 10.0
    min_inliers: int = 64
    min_plane_pixel_count: int = 500
    min_plane_sfm_count: int = 0
    max_planes: int = 80
    merge_angle_deg: float = 5.0
    merge_dist: float = 0.05
    merge_neighbor_dilate_px: int = 10
    cluster_block_size: int = 16
    density_radius: int = 0
    density_relative_max: float = 0.2
    sfm_refinement_min_points: int = 10
    sfm_refinement_dist_th: float = 0.1
    min_plane_3d_occupancy: float = 0.0
    plane_3d_occupancy_cell_size: float = 0.01  # metric; scaled by metric_scale at __init__
    min_plane_coherence: float = 0.8
    plane_coherence_step_ratio: float = 3.0
    gap_fill_max_px: int = 16  # image-space leash for filling unassigned pixels near plane masks; 0 disables
    gap_fill_dist_factor: float = 0.5  # multiplier on dist_th for the 3D consistency check during gap fill
    save_colorized_cloud: bool = False
    save_statistics: bool = False
    save_overlay_image: bool = False
    save_updated_maps: bool = False
    save_plane_data: bool = True  # write {keyframe}_planes.png (uint8 plane-id map, 255=unassigned) + {keyframe}_planes.json (plane equations)
    save_plane_errors: bool = (
        False  # write {keyframe}-errors.png — per-pixel fit-error heatmap against each pixel's assigned plane
    )
    apply_plane_registration: bool = True
    projection: colmap_interface.DepthProjection = colmap_interface.DepthProjection.EQUIRECTANGULAR
    verbose: bool = False
    seed: int = 0

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _validate_ranges(self) -> "PlaneClusterConfig":
        if self.projection not in colmap_interface.DepthProjection:
            raise ValueError(f"Invalid projection: {self.projection}")
        if self.dmin >= self.dmax:
            raise ValueError(f"dmin must be < dmax (got {self.dmin} >= {self.dmax})")
        if self.ransac_iterations <= 0:
            raise ValueError("ransac_iterations must be > 0")
        if self.min_inliers <= 0:
            raise ValueError("min_inliers must be > 0")
        if self.max_planes <= 0:
            raise ValueError("max_planes must be > 0")
        if self.merge_neighbor_dilate_px < 0:
            raise ValueError("merge_neighbor_dilate_px must be >= 0")
        if not 0.0 <= self.min_plane_coherence <= 1.0:
            raise ValueError(f"min_plane_coherence must be in [0, 1] (got {self.min_plane_coherence})")
        if self.plane_coherence_step_ratio <= 1.0:
            raise ValueError(f"plane_coherence_step_ratio must be > 1 (got {self.plane_coherence_step_ratio})")
        if self.gap_fill_max_px < 0:
            raise ValueError(f"gap_fill_max_px must be >= 0 (got {self.gap_fill_max_px})")
        if self.gap_fill_dist_factor <= 0.0:
            raise ValueError(f"gap_fill_dist_factor must be > 0 (got {self.gap_fill_dist_factor})")
        return self


# 5x5 ones kernel for 2-pixel 8-connected erosion in `_estimate_plane_coherence`.
# Built once to avoid per-call allocation when filter_planes scans every plane.
_COHERENCE_ERODE_KERNEL: np.ndarray = np.ones((5, 5), dtype=np.uint8)


# Kelly's 20 colors of maximum contrast (the classic 22 minus black/white), in RGB order.
# Designed for categorical labels that remain visually distinguishable even when adjacent.
_DISTINCT_PLANE_PALETTE_RGB: np.ndarray = np.array(
    [
        [0xF3, 0xC3, 0x00],
        [0x87, 0x56, 0x92],
        [0xF3, 0x84, 0x00],
        [0xA1, 0xCA, 0xF1],
        [0xBE, 0x00, 0x32],
        [0xC2, 0xB2, 0x80],
        [0x84, 0x84, 0x82],
        [0x00, 0x88, 0x56],
        [0xE6, 0x8F, 0xAC],
        [0x00, 0x67, 0xA5],
        [0xF9, 0x93, 0x79],
        [0x60, 0x4E, 0x97],
        [0xF6, 0xA6, 0x00],
        [0xB3, 0x44, 0x6C],
        [0xDC, 0xD3, 0x00],
        [0x88, 0x2D, 0x17],
        [0x8D, 0xB6, 0x00],
        [0x65, 0x45, 0x22],
        [0xE2, 0x58, 0x22],
        [0x2B, 0x3D, 0x26],
    ],
    dtype=np.uint8,
)


def _build_plane_palette(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return an (n, 3) uint8 RGB palette. The first ``len(_DISTINCT_PLANE_PALETTE_RGB)``
    entries come from Kelly's max-contrast list so adjacent plane ids are visually distinct;
    any excess entries are filled with random RGB from ``rng`` as a soft fallback.
    """
    if n <= 0:
        return np.zeros((0, 3), dtype=np.uint8)
    k = _DISTINCT_PLANE_PALETTE_RGB.shape[0]
    if n <= k:
        return _DISTINCT_PLANE_PALETTE_RGB[:n].copy()
    extra = rng.integers(0, 256, size=(n - k, 3), dtype=np.uint8)
    return np.vstack([_DISTINCT_PLANE_PALETTE_RGB, extra])


class PlaneClustering:
    """Plane clustering for a single frame. Holds ci, conf, frame_idx; run() returns plane_id_map and planes; save methods write outputs when enabled by config flags."""

    def __init__(
        self,
        ci: colmap_interface.ColmapInterface,
        conf: PlaneClusterConfig,
    ) -> None:
        self.ci = ci
        self.conf = conf
        self._plane_id_map: np.ndarray | None = None
        self._planes: list[np.ndarray] = []
        self._out_dir: Path | None = None
        self._frame_info: dict[str, Any] | None = None
        self._dmap: np.ndarray | None = None
        self._flat_points: np.ndarray | None = None
        self._flat_normals: np.ndarray | None = None
        self._flat_valid: np.ndarray | None = None
        self._assigned: np.ndarray | None = None
        self._colors: np.ndarray | None = None
        self._palette: np.ndarray | None = None
        self._valid_map: np.ndarray | None = None
        self._plane_sfm_point_ids: dict[int, np.ndarray] = {}
        self._phase_times: dict[str, float] = {}

        # convert thresholds given in metric_scale to colmap (not necessarily metric)'s scale
        if not np.isfinite(self.conf.metric_scale) or self.conf.metric_scale <= 0.0:
            raise ValueError(f"conf.metric_scale must be a finite positive value, got {self.conf.metric_scale!r}")
        if self.conf.metric_scale != 1.0:
            self.conf.dmin = self.conf.dmin / self.conf.metric_scale
            self.conf.dmax = self.conf.dmax / self.conf.metric_scale
            self.conf.dist_th = self.conf.dist_th / self.conf.metric_scale
            self.conf.merge_dist = self.conf.merge_dist / self.conf.metric_scale
            self.conf.sfm_refinement_dist_th = self.conf.sfm_refinement_dist_th / self.conf.metric_scale
            self.conf.plane_3d_occupancy_cell_size = self.conf.plane_3d_occupancy_cell_size / self.conf.metric_scale
            self.conf.metric_scale = 1.0

    def clear_state(self) -> None:
        """Reset per-run cached state so the instance can be reused."""
        self._plane_id_map = None
        self._planes = []
        self._out_dir = None
        self._frame_info = None
        self._dmap = None
        self._flat_points = None
        self._flat_normals = None
        self._flat_valid = None
        self._assigned = None
        self._colors = None
        self._palette = None
        self._valid_map = None
        self._plane_sfm_point_ids = {}
        self._phase_times = {}

    @contextlib.contextmanager
    def _phase(self, name: str) -> Iterator[None]:
        """Time a phase, accumulating the elapsed seconds into ``self._phase_times[name]``."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._phase_times[name] = self._phase_times.get(name, 0.0) + (time.perf_counter() - t0)

    def _log_phase_summary(self) -> None:
        """Log a per-frame breakdown of accumulated phase times, sorted by descending cost."""
        if not self._phase_times:
            return
        total = sum(self._phase_times.values())
        if total <= 0.0:
            return
        keyframe = "?"
        if self._frame_info is not None:
            keyframe = str(self._frame_info.get("keyframe_name", "?"))
        breakdown = "  ".join(
            f"{name}={t:.3f}s({100.0 * t / total:.0f}%)"
            for name, t in sorted(self._phase_times.items(), key=lambda kv: -kv[1])
        )
        log_fn = logger.info if self.conf.verbose else logger.debug
        log_fn("[profile] %s total=%.3fs  %s", keyframe, total, breakdown)

    def run_clustering(
        self, frame_info: dict[str, Any], dmap: np.ndarray, nmap: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray], dict[int, np.ndarray]]:
        """Cluster planar regions in a single frame and return per-pixel plane ids, plane equations, and per-plane SfM point ids."""
        self.clear_state()
        self._frame_info = frame_info

        with self._phase("prepare"):
            valid_map = (dmap > self.conf.dmin) & (dmap < self.conf.dmax)
            points_map = utils.depth_map_to_world_points(self._frame_info, dmap, self.conf.projection)

            if self.conf.density_radius > 0:
                valid_map = self._filter_low_density(
                    points_map, valid_map, self.conf.density_radius, self.conf.density_relative_max
                )

            cam_center = np.asarray(self._frame_info["c"], dtype=np.float32)
            flat_points = points_map.reshape(-1, 3)
            flat_normals = nmap.reshape(-1, 3)
            flat_valid = valid_map.reshape(-1)
            flat_normals = orient_normals_to_camera(flat_points, flat_normals, cam_center)
            flat_normals = flat_normals / np.maximum(np.linalg.norm(flat_normals, axis=1, keepdims=True), 1e-8)
            cos_th = float(np.cos(np.deg2rad(self.conf.normal_angle_deg)))

        planes: list[np.ndarray] = []
        plane_indices: list[np.ndarray] = []
        with self._phase("region_cluster"):
            regions = self._cluster_depthmap_regions(
                flat_normals.reshape(valid_map.shape + (3,)),
                valid_map,
            )
            regions = sorted(regions, key=lambda r: r.size, reverse=True)

        rng = np.random.default_rng(int(self.conf.seed))
        with self._phase("ransac"):
            for region in regions[: self.conf.max_planes]:
                plane, inliers = ransac_plane(
                    flat_points,
                    flat_normals,
                    region,
                    iterations=self.conf.ransac_iterations,
                    dist_th=self.conf.dist_th,
                    cos_th=cos_th,
                    cam_center=cam_center,
                    rng=rng,
                )
                if plane is None or inliers.size < self.conf.min_inliers:
                    continue
                planes.append(plane)
                plane_indices.append(inliers)

        if not planes:
            self._plane_id_map = np.full(valid_map.shape, -1, dtype=np.int32)
            self._planes = []
            self._plane_sfm_point_ids = {}
            self._out_dir = self.conf.dataset / self.conf.out_dir
            self._dmap = dmap
            self._flat_points = flat_points
            self._flat_normals = flat_normals
            self._flat_valid = flat_valid
            self._assigned = np.full(flat_points.shape[0], -1, dtype=np.int32)
            self._colors = np.zeros((flat_points.shape[0], 3), dtype=np.uint8)
            self._palette = np.zeros((0, 3), dtype=np.uint8)
            self._valid_map = valid_map
            return self._plane_id_map, self._planes, self._plane_sfm_point_ids

        with self._phase("refit"):
            refit_planes = []
            for idx in plane_indices:
                plane = plane_from_points(flat_points[idx])
                if plane is None:
                    continue
                if cam_center is not None:
                    plane = orient_plane_to_camera(plane, cam_center, flat_points[idx[0]])
                refit_planes.append(plane)

        with self._phase("merge"):
            planes, plane_indices = self._merge_planes(
                flat_points,
                refit_planes,
                plane_indices,
                cam_center,
                valid_map.shape,
            )

        with self._phase("assign_init"):
            assigned = np.full(flat_points.shape[0], -1, dtype=np.int32)
            if plane_indices:
                all_idx = np.concatenate(plane_indices)
                all_pid = np.repeat(
                    np.arange(len(plane_indices), dtype=np.int32),
                    [len(x) for x in plane_indices],
                )
                assigned[all_idx] = all_pid

            palette = _build_plane_palette(max(1, len(planes)), rng)
            plane_colors = np.zeros((flat_points.shape[0], 3), dtype=np.uint8)
            assigned_valid = assigned >= 0
            plane_colors[assigned_valid] = palette[assigned[assigned_valid]]
            colors = plane_colors

            plane_id_map = assigned.reshape(valid_map.shape)

            self._plane_id_map = plane_id_map
            self._planes = planes
            self._out_dir = self.conf.dataset / self.conf.out_dir
            self._dmap = dmap
            self._flat_points = flat_points
            self._flat_normals = flat_normals
            self._flat_valid = flat_valid
            self._assigned = assigned
            self._colors = colors
            self._palette = palette
            self._valid_map = valid_map

        with self._phase("gap_fill"):
            self._fill_unassigned_near_planes()

        if self.conf.apply_plane_registration:
            with self._phase("sfm_refine"):
                self.refine_planes_by_sfm(frame_info)

        with self._phase("filter"):
            self.filter_planes(
                min_count=self.conf.min_plane_pixel_count,
                min_sfm_points=self.conf.min_plane_sfm_count,
                min_occupancy=self.conf.min_plane_3d_occupancy,
                min_coherence=self.conf.min_plane_coherence,
                coherence_step_ratio=self.conf.plane_coherence_step_ratio,
            )

        return self._plane_id_map, self._planes, self._plane_sfm_point_ids

    def run(self, frame_id: int) -> tuple[np.ndarray | None, list[np.ndarray] | None, dict[int, np.ndarray] | None]:
        """Run clustering for a COLMAP frame id; returns (plane_id_map, planes, plane_sfm_point_ids)."""
        conf = self.conf
        if frame_id not in self.ci.frame_ids():
            raise ValueError(f"Frame ID {frame_id} not found in COLMAP")

        frame_info = self.ci.get_frame_info(frame_id)
        dmap_path = conf.dataset / conf.dmap_folder / f"{frame_info['keyframe_name']}.npy"
        if not dmap_path.exists():
            logger.warning(f"Depthmap not found: {dmap_path}")
            return None, None, None

        with self._phase("load_dmap"):
            dmap = np.load(dmap_path)
        with self._phase("compute_normals"):
            nmap = utils.estimate_normal_map_gradient(frame_info, dmap, conf.projection)

        return self.run_clustering(frame_info, dmap, nmap)

    @staticmethod
    def _filter_low_density(
        points: np.ndarray,
        valid: np.ndarray,
        radius: int,
        relative_max: float,
    ) -> np.ndarray:
        """Mask out pixels in low-density 3D regions using Open3D statistical outlier removal."""

        valid_flat = valid.ravel()
        valid_idx = np.where(valid_flat)[0]
        if valid_idx.size <= 1:
            return valid
        nb_neighbors = min(max(8, (2 * radius + 1) ** 2 - 1), valid_idx.size - 1)
        std_ratio = max(0.1, 10.0 * relative_max)

        points_valid = np.ascontiguousarray(points.reshape(-1, 3)[valid_idx], dtype=np.float64)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_valid)
        _, inlier_indices = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio,
            print_progress=False,
        )
        inlier_indices = np.asarray(inlier_indices)
        kept_flat_idx = valid_idx[inlier_indices]
        out = np.zeros_like(valid_flat, dtype=bool)
        out[kept_flat_idx] = True
        return out.reshape(valid.shape)

    def _cluster_depthmap_regions(
        self,
        normals: np.ndarray,
        valid: np.ndarray,
    ) -> list[np.ndarray]:
        """Cluster regions by similar normals using grid-and-merge: partition into blocks,
        merge adjacent blocks with similar normals via union-find, then assign pixels to clusters.
        Faster than seed BFS when the grid is large."""
        cos_th = float(np.cos(np.deg2rad(self.conf.normal_angle_deg)))
        min_region_size = self.conf.min_inliers
        h, w = valid.shape
        h_s, w_s = valid.shape
        w_int = int(w_s)

        block_size = max(1, min(self.conf.cluster_block_size, h_s, w_s))
        num_by = (h_s + block_size - 1) // block_size
        num_bx = (w_s + block_size - 1) // block_size
        if num_by <= 0 or num_bx <= 0:
            return []

        normals_flat = np.ascontiguousarray(normals.reshape(-1, 3), dtype=np.float64)
        valid_flat = valid.reshape(-1)
        valid_flat_idx = np.where(valid_flat)[0]
        by_flat = (valid_flat_idx // w_int) // block_size
        bx_flat = (valid_flat_idx % w_int) // block_size

        block_sum = np.zeros((num_by, num_bx, 3), dtype=np.float64)
        block_count = np.zeros((num_by, num_bx), dtype=np.int32)
        np.add.at(block_sum, (by_flat, bx_flat), normals_flat[valid_flat_idx])
        np.add.at(block_count, (by_flat, bx_flat), 1)

        block_norm = np.linalg.norm(block_sum, axis=2)
        valid_block = (block_count >= 1) & (block_norm > 1e-12)
        block_normal = np.zeros_like(block_sum)
        np.divide(block_sum, block_norm[:, :, np.newaxis], out=block_normal, where=valid_block[:, :, np.newaxis])

        n_blocks = num_by * num_bx
        parent = np.arange(n_blocks, dtype=np.int32)

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        for by in range(num_by):
            for bx in range(num_bx):
                if not valid_block[by, bx]:
                    continue
                idx = by * num_bx + bx
                ni = block_normal[by, bx]
                for dby, dbx in ((1, 0), (0, 1)):
                    nby, nbx = by + dby, bx + dbx
                    if nby < num_by and nbx < num_bx and valid_block[nby, nbx]:
                        nj = block_normal[nby, nbx]
                        if ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2] >= cos_th:
                            union(idx, nby * num_bx + nbx)

        roots = set()
        for by in range(num_by):
            for bx in range(num_bx):
                if valid_block[by, bx]:
                    roots.add(find(by * num_bx + bx))
        root_to_cid = {r: c for c, r in enumerate(sorted(roots))}
        n_clusters = len(root_to_cid)
        block_cid = np.full((num_by, num_bx), -1, dtype=np.int32)
        for by in range(num_by):
            for bx in range(num_bx):
                if valid_block[by, bx]:
                    block_cid[by, bx] = root_to_cid[find(by * num_bx + bx)]

        cid_flat = block_cid[by_flat, bx_flat]
        regions = []
        for cid in range(n_clusters):
            mask = cid_flat == cid
            arr = valid_flat_idx[mask].astype(np.int32)
            if arr.size >= min_region_size:
                regions.append(arr)
        return regions

    @staticmethod
    def _update_mean_from_sum(sum_normal: np.ndarray) -> np.ndarray:
        """Update unit-mean normal from accumulated sum."""
        mean_norm = sum_normal[0] * sum_normal[0] + sum_normal[1] * sum_normal[1] + sum_normal[2] * sum_normal[2]
        if mean_norm > 1e-12:
            mean = sum_normal / np.sqrt(mean_norm)
            return cast(np.ndarray, mean)
        return cast(np.ndarray, sum_normal)

    @staticmethod
    def _update_mean_inplace(sum_normal: np.ndarray, mean_out: np.ndarray) -> None:
        """Write unit-mean normal from sum_normal into mean_out (no allocation)."""
        mean_norm = sum_normal[0] * sum_normal[0] + sum_normal[1] * sum_normal[1] + sum_normal[2] * sum_normal[2]
        if mean_norm > 1e-12:
            norm = np.sqrt(mean_norm)
            mean_out[0] = sum_normal[0] / norm
            mean_out[1] = sum_normal[1] / norm
            mean_out[2] = sum_normal[2] / norm
        else:
            mean_out[0] = sum_normal[0]
            mean_out[1] = sum_normal[1]
            mean_out[2] = sum_normal[2]

    @staticmethod
    def _bbox_from_indices(idx: np.ndarray, w: int) -> tuple[int, int, int, int]:
        """Return (rmin, rmax, cmin, cmax) bbox from flat pixel indices."""
        r = idx // w
        c = idx % w
        return int(r.min()), int(r.max()), int(c.min()), int(c.max())

    @staticmethod
    def _regions_2d_neighbors(
        idx_i: np.ndarray,
        idx_j: np.ndarray,
        bbox_i: tuple[int, int, int, int],
        bbox_j: tuple[int, int, int, int],
        h: int,
        w: int,
        dilate_px: int,
    ) -> bool:
        """Return True if any pixel of region i is within `dilate_px` of region j (Chebyshev distance)."""
        # Plane regions are pixel-disjoint, so dilate_px=0 would never merge anything; treat as "must touch".
        pad = max(1, dilate_px)
        ra0, ra1, ca0, ca1 = bbox_i
        rb0, rb1, cb0, cb1 = bbox_j
        if ra1 + pad < rb0 or rb1 + pad < ra0:
            return False
        if ca1 + pad < cb0 or cb1 + pad < ca0:
            return False

        rmin = max(0, min(ra0, rb0) - pad)
        rmax = min(h, max(ra1, rb1) + pad + 1)
        cmin = max(0, min(ca0, cb0) - pad)
        cmax = min(w, max(ca1, cb1) + pad + 1)
        sub_h = rmax - rmin
        sub_w = cmax - cmin

        ri = (idx_i // w).astype(np.intp) - rmin
        ci = (idx_i % w).astype(np.intp) - cmin
        in_i = (ri >= 0) & (ri < sub_h) & (ci >= 0) & (ci < sub_w)
        mask_i = np.zeros((sub_h, sub_w), dtype=np.uint8)
        mask_i[ri[in_i], ci[in_i]] = 1

        k = 2 * pad + 1
        kernel = np.ones((k, k), dtype=np.uint8)
        dilated = cv2.dilate(mask_i, kernel)

        rj = (idx_j // w).astype(np.intp) - rmin
        cj = (idx_j % w).astype(np.intp) - cmin
        in_j = (rj >= 0) & (rj < sub_h) & (cj >= 0) & (cj < sub_w)
        return bool(dilated[rj[in_j], cj[in_j]].any())

    def _merge_planes(
        self,
        points: np.ndarray,
        planes: list[np.ndarray],
        plane_indices: list[np.ndarray],
        cam_center: np.ndarray | None,
        image_shape: tuple[int, int],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Merge compatible planes based on angle, distance, and 2D adjacency thresholds."""
        if len(planes) < 2:
            return planes, plane_indices

        h, w = image_shape
        merge_angle_deg = self.conf.merge_angle_deg
        merge_dist = self.conf.merge_dist
        dilate_px = self.conf.merge_neighbor_dilate_px
        cos_th = float(np.cos(np.deg2rad(merge_angle_deg)))
        changed = True
        while changed:
            changed = False
            bboxes = [self._bbox_from_indices(idx, w) for idx in plane_indices]
            new_planes: list[np.ndarray] = []
            new_indices: list[np.ndarray] = []
            used = [False] * len(planes)
            for i in range(len(planes)):
                if used[i]:
                    continue
                pi = planes[i]
                ni = pi[:3]
                di = pi[3]
                idx = plane_indices[i]
                bbox_i = bboxes[i]
                for j in range(i + 1, len(planes)):
                    if used[j]:
                        continue
                    pj = planes[j]
                    nj = pj[:3]
                    dj = pj[3]
                    if np.dot(ni, nj) < cos_th:
                        continue
                    if abs(di - dj) > merge_dist:
                        continue
                    if not self._regions_2d_neighbors(idx, plane_indices[j], bbox_i, bboxes[j], h, w, dilate_px):
                        continue
                    idx = np.concatenate([idx, plane_indices[j]])
                    bj = bboxes[j]
                    bbox_i = (
                        min(bbox_i[0], bj[0]),
                        max(bbox_i[1], bj[1]),
                        min(bbox_i[2], bj[2]),
                        max(bbox_i[3], bj[3]),
                    )
                    used[j] = True
                    changed = True
                plane = plane_from_points(points[idx])
                if plane is None:
                    continue
                if cam_center is not None:
                    plane = orient_plane_to_camera(plane, cam_center, points[idx[0]])
                new_planes.append(plane)
                new_indices.append(idx)
                used[i] = True
            planes = new_planes
            plane_indices = new_indices
        return planes, plane_indices

    def save_colorized_cloud(self) -> None:
        """Write a colorized plane point cloud if enabled."""
        if not self.conf.save_colorized_cloud or self._out_dir is None:
            return
        assert self._frame_info is not None
        assert self._flat_points is not None and self._flat_normals is not None
        assert self._colors is not None and self._flat_valid is not None
        self._out_dir.mkdir(parents=True, exist_ok=True)
        valid_idx = np.where(self._flat_valid)[0]
        out_ply = self._out_dir / f"{self._frame_info['keyframe_name']}-planes.ply"
        utils.save_point_cloud(
            self._flat_points[valid_idx],
            self._colors[valid_idx],
            self._flat_normals[valid_idx],
            out_ply,
        )
        logger.info("Wrote %s", out_ply)

    def save_sfm_planes_cloud(self) -> None:
        """Write SfM points in this frame's FoV, colored by plane label (gray for unassigned).

        Verbose-only diagnostic. Filename: ``{keyframe_name}-sfm-planes.ply``. Reuses
        ``self._palette`` so the colors match those of the dmap-derived ``-planes.ply``
        cloud written by :meth:`save_colorized_cloud`.
        """
        if not self.conf.verbose or self._out_dir is None or not self._planes:
            return
        assert self._frame_info is not None and self._palette is not None

        frame_id = int(self._frame_info["frame_id"])
        try:
            fov_point_ids = self.ci.get_frame_fov_point_ids(frame_id)
        except RuntimeError as exc:
            logger.debug("Frame %s: skipping sfm-planes cloud (%s)", self._frame_info["keyframe_name"], exc)
            return
        if fov_point_ids.size == 0:
            return

        # Build a {sfm_point_id -> plane_pid} map from per-plane assignments.
        pid_by_point: dict[int, int] = {}
        for pid, ids in self._plane_sfm_point_ids.items():
            for pt_id in np.asarray(ids, dtype=np.int64).tolist():
                pid_by_point[int(pt_id)] = int(pid)

        # Color by plane palette; gray fallback for FoV points not assigned to any plane.
        gray = np.array([128, 128, 128], dtype=np.uint8)
        colors = np.empty((fov_point_ids.size, 3), dtype=np.uint8)
        for i, pt_id in enumerate(fov_point_ids.tolist()):
            matched_pid = pid_by_point.get(int(pt_id))
            colors[i] = self._palette[matched_pid] if matched_pid is not None else gray

        try:
            xyz = self.ci.get_points3d_xyz(fov_point_ids)
        except ValueError as exc:
            logger.debug("Frame %s: skipping sfm-planes cloud (%s)", self._frame_info["keyframe_name"], exc)
            return

        self._out_dir.mkdir(parents=True, exist_ok=True)
        out_ply = self._out_dir / f"{self._frame_info['keyframe_name']}-sfm-planes.ply"
        utils.save_point_cloud(xyz, colors, None, out_ply)
        logger.debug("Wrote %s", out_ply)

    def save_statistics(self) -> None:
        """Save plane statistics JSON if enabled."""
        if not self.conf.save_statistics or self._out_dir is None or not self._planes:
            return
        assert self._frame_info is not None
        assert self._assigned is not None and self._planes is not None
        self._out_dir.mkdir(parents=True, exist_ok=True)

        # Pairwise angular deviation (deg) between plane normals. Normals here are
        # camera-oriented (via orient_plane_to_camera), so we keep the signed dot product:
        # 0° -> same direction, 180° -> anti-parallel. Diagonal is 0.
        unit_normals = np.zeros((len(self._planes), 3), dtype=np.float64)
        for pid, plane in enumerate(self._planes):
            v = np.asarray(plane[:3], dtype=np.float64)
            nn = float(np.linalg.norm(v))
            if nn > 1e-12:
                unit_normals[pid] = v / nn
        dots = np.clip(unit_normals @ unit_normals.T, -1.0, 1.0)
        deviations_deg = np.degrees(np.arccos(dots))

        stats: list[dict[str, Any]] = []
        for pid, plane in enumerate(self._planes):
            n = plane[:3]
            count = int((self._assigned == pid).sum())
            sfm_ids = self._plane_sfm_point_ids.get(pid)
            n_sfm_points = int(len(sfm_ids)) if sfm_ids is not None else 0
            entry: dict[str, Any] = {
                "plane_id": pid,
                "inliers": count,
                "n_sfm_points": n_sfm_points,
                "normal": n.tolist(),
                "d": float(plane[3]),
                "deviations_deg": [round(float(a), 3) for a in deviations_deg[pid]],
                "occupancy": self._estimate_plane_occupancy(pid, self.conf.plane_3d_occupancy_cell_size),
                "coherence": self._estimate_plane_coherence(pid, self.conf.plane_coherence_step_ratio),
            }
            stats.append(entry)

        path = self._out_dir / f"{self._frame_info['keyframe_name']}-stats.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        logger.debug("Wrote %s", path)

    def save_overlay_image(self) -> None:
        """Save a 2D overlay visualization of plane assignments if enabled."""
        if not self.conf.save_overlay_image or self._out_dir is None or not self._planes:
            return
        assert self._dmap is not None and self._frame_info is not None
        assert self._flat_points is not None and self._flat_valid is not None
        assert self._assigned is not None and self._palette is not None
        self._out_dir.mkdir(parents=True, exist_ok=True)
        try:
            h, w = self._dmap.shape
            valid_idx = np.where(self._flat_valid)[0]
            if self.conf.projection == DepthProjection.EQUIRECTANGULAR:
                uvd = utils.world_points_to_uvd_in_spherical(self._flat_points[valid_idx], self._frame_info, w)
            elif self.conf.projection == DepthProjection.PINHOLE:
                uvd = utils.world_points_to_uvd_in_pinhole(self._flat_points[valid_idx], self._frame_info, (w, h))
            else:
                raise ValueError(f"Invalid projection: {self.conf.projection}")

            iu = uvd[:, 0].astype(np.int32)
            iv = uvd[:, 1].astype(np.int32)
            depth = uvd[:, 2]
            in_bounds = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h) & np.isfinite(depth)

            plane_img = np.zeros((h * w, 3), dtype=np.uint8)
            if np.any(in_bounds):
                iu_v = iu[in_bounds]
                iv_v = iv[in_bounds]
                depth_v = depth[in_bounds]
                pid_v = self._assigned[valid_idx[in_bounds]]

                # Vectorized z-buffer: sort by ascending depth so the first occurrence of each
                # output-pixel index is the closest point. np.unique with return_index then
                # picks that first occurrence per unique pixel (replaces the per-point Python
                # for-loop that scaled with frame size).
                flat_uv = iv_v.astype(np.int64) * w + iu_v
                order = np.argsort(depth_v, kind="stable")
                flat_uv_sorted = flat_uv[order]
                pid_sorted = pid_v[order]
                unique_uv, first_idx = np.unique(flat_uv_sorted, return_index=True)
                winning_pid = pid_sorted[first_idx]

                # Skip pixels whose closest point is unassigned (matches the original "stays
                # black" behavior when the front-most point has pid < 0).
                keep = winning_pid >= 0
                if np.any(keep):
                    plane_img[unique_uv[keep]] = self._palette[winning_pid[keep]]
            plane_img = plane_img.reshape(h, w, 3)

            path = self._out_dir / f"{self._frame_info['keyframe_name']}-overlay.png"
            # PNG defaults are slow for run-length-friendly label/overlay data; tune.
            cv2.imwrite(
                str(path),
                cv2.cvtColor(plane_img, cv2.COLOR_RGB2BGR),
                [
                    cv2.IMWRITE_PNG_COMPRESSION,
                    1,
                    cv2.IMWRITE_PNG_STRATEGY,
                    cv2.IMWRITE_PNG_STRATEGY_RLE,
                ],
            )
            logger.debug("Wrote %s", path)
        except Exception as exc:  # pragma: no cover - optional overlay
            logger.warning("Skipping overlay due to error: %s", exc)

    def save_plane_data(self) -> None:
        """Write a per-pixel plane-id image and a JSON of plane equations for this frame.

        Outputs (both keyed by ``{keyframe_name}``):
          - ``{keyframe_name}_planes.png`` — single-channel uint8; pixel value is the plane id
            in ``[0, N)``, with ``255`` reserved for unassigned/invalid pixels.
          - ``{keyframe_name}_planes.json`` — dict mapping ``"<plane_id>" -> [nx, ny, nz, d]``.
        """
        if not self.conf.save_plane_data or self._out_dir is None:
            return
        if self._plane_id_map is None or self._frame_info is None:
            return

        n_planes = len(self._planes)
        if n_planes > 255:
            logger.warning(
                "plane count %d exceeds 254; planes >= 255 will alias to unassigned in the plane-id image",
                n_planes,
            )

        # int32 -> uint8 wraps -1 to 255 and truncates ids >= 256 the same way np.where would,
        # but without allocating an int32 intermediate the size of the frame.
        plane_id_img = self._plane_id_map.astype(np.uint8)

        self._out_dir.mkdir(parents=True, exist_ok=True)
        keyframe = self._frame_info["keyframe_name"]
        png_path = self._out_dir / f"{keyframe}_planes.png"
        # Label data is run-length-friendly; RLE strategy + compression level 1 is much
        # faster than cv2's defaults and produces equally small files for this kind of input.
        cv2.imwrite(
            str(png_path),
            plane_id_img,
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                1,
                cv2.IMWRITE_PNG_STRATEGY,
                cv2.IMWRITE_PNG_STRATEGY_RLE,
            ],
        )

        planes_dict = {str(pid): [float(c) for c in plane] for pid, plane in enumerate(self._planes)}
        json_path = self._out_dir / f"{keyframe}_planes.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(planes_dict, f, indent=2)

        logger.debug("Wrote %s and %s", png_path, json_path)

    def save_plane_errors(self) -> None:
        """Write a per-pixel fit-error heatmap for the assigned plane at every pixel.

        For each pixel assigned to plane ``p`` the error is ``|n_p . point + d_p|`` (distance
        to the plane in world units). Errors are mapped through ``cv2.COLORMAP_TURBO`` after
        clipping/scaling to ``[0, conf.dist_th]``: cool/blue = tight fit, warm/red = near
        the inlier threshold. Unassigned or invalid pixels stay pure black so the plane
        extents read clearly. Filename: ``{keyframe_name}-errors.png``.

        Normalization is global across planes (same ``[0, dist_th]`` scale), so red in one
        plane means the same physical error as red in another — comparable across planes.
        Per-plane stats (mean/max) are logged at DEBUG level for diagnostics.
        """
        if not self.conf.save_plane_errors or self._out_dir is None or not self._planes:
            return
        if (
            self._plane_id_map is None
            or self._assigned is None
            or self._flat_points is None
            or self._frame_info is None
        ):
            return

        H, W = self._plane_id_map.shape

        # Pre-stack plane normals (normalized) and offsets for vectorized lookup.
        plane_arr = np.asarray(self._planes, dtype=np.float64)
        p_norms = np.linalg.norm(plane_arr[:, :3], axis=1, keepdims=True)
        p_normals = plane_arr[:, :3] / np.maximum(p_norms, 1e-12)
        p_offsets = plane_arr[:, 3]

        assigned = self._assigned
        valid_assigned = assigned >= 0
        flat_idx = np.where(valid_assigned)[0]

        if flat_idx.size == 0:
            heatmap = np.zeros((H, W, 3), dtype=np.uint8)
        else:
            pts = self._flat_points[flat_idx].astype(np.float64, copy=False)
            pids = assigned[flat_idx]
            sel_normals = p_normals[pids]
            sel_offsets = p_offsets[pids]
            errs = np.abs(np.einsum("ij,ij->i", pts, sel_normals) + sel_offsets)

            dist_th = max(float(self.conf.dist_th), 1e-9)
            err_uint8 = (np.clip(errs / dist_th, 0.0, 1.0) * 255.0).astype(np.uint8)

            err_img_flat = np.zeros(H * W, dtype=np.uint8)
            err_img_flat[flat_idx] = err_uint8
            err_img = err_img_flat.reshape(H, W)

            heatmap = cv2.applyColorMap(err_img, cv2.COLORMAP_TURBO)
            # applyColorMap stamps the colormap's 0-value color onto unassigned pixels.
            # Force them to true black so plane extents are obvious.
            heatmap[~valid_assigned.reshape(H, W)] = 0

            for pid in range(len(self._planes)):
                mask = pids == pid
                if not mask.any():
                    continue
                p_errs = errs[mask]
                logger.debug(
                    "[plane_errors] pid=%d n=%d mean=%.5f median=%.5f max=%.5f (dist_th=%.5f)",
                    pid,
                    int(mask.sum()),
                    float(p_errs.mean()),
                    float(np.median(p_errs)),
                    float(p_errs.max()),
                    dist_th,
                )

        self._out_dir.mkdir(parents=True, exist_ok=True)
        keyframe = self._frame_info["keyframe_name"]
        path = self._out_dir / f"{keyframe}-errors.png"
        # applyColorMap returns BGR already, so no cvtColor; tune PNG params like the other saves.
        cv2.imwrite(
            str(path),
            heatmap,
            [
                cv2.IMWRITE_PNG_COMPRESSION,
                1,
                cv2.IMWRITE_PNG_STRATEGY,
                cv2.IMWRITE_PNG_STRATEGY_RLE,
            ],
        )
        logger.debug("Wrote %s", path)

    def _update_maps_and_save_plane_fit(self) -> None:
        """Project assigned pixels onto their planes, set normals to plane normal; update dmap/nmap and save updated point cloud."""
        assert self._out_dir is not None
        assert self._dmap is not None and self._frame_info is not None
        assert self._flat_points is not None and self._flat_normals is not None
        assert self._flat_valid is not None and self._assigned is not None
        assert self._planes is not None and self._colors is not None
        dmap = self._dmap
        flat_points = self._flat_points
        flat_normals = self._flat_normals
        flat_valid = self._flat_valid
        assigned = self._assigned
        planes = self._planes
        colors = self._colors
        h, w = dmap.shape
        updated_flat_points = flat_points.copy()
        updated_flat_normals = flat_normals.copy()
        for pid in range(len(planes)):
            n = np.asarray(planes[pid][:3], dtype=np.float32)
            d = float(planes[pid][3])
            idx = np.where(assigned == pid)[0]
            if idx.size == 0:
                continue
            signed_dist = updated_flat_points[idx] @ n + d
            updated_flat_points[idx] -= (signed_dist[:, np.newaxis] * n).astype(np.float32)
            updated_flat_normals[idx] = n

        R = np.asarray(self._frame_info["R"], dtype=np.float32)
        t = np.asarray(self._frame_info["t"], dtype=np.float32)
        assigned_map = assigned.reshape(h, w)
        pts_3d = updated_flat_points.reshape(h, w, 3)
        cam_pts = pts_3d @ R.T + t
        depth_vals = np.linalg.norm(cam_pts, axis=-1).astype(np.float32)
        dmap_updated = dmap.copy()
        dmap_updated[assigned_map >= 0] = depth_vals[assigned_map >= 0]
        np.save(self._out_dir / f"{self._frame_info['keyframe_name']}-dmap-planes.npy", dmap_updated)

        nmap_updated = updated_flat_normals.reshape(h, w, 3)
        np.save(self._out_dir / f"{self._frame_info['keyframe_name']}-nmap-planes.npy", nmap_updated)

        valid_idx = np.where(flat_valid)[0]
        out_ply_updated = self._out_dir / f"{self._frame_info['keyframe_name']}-planes-updated.ply"
        utils.save_point_cloud(
            updated_flat_points[valid_idx],
            colors[valid_idx],
            updated_flat_normals[valid_idx],
            out_ply_updated,
        )
        logger.debug(
            "Wrote updated dmap=%s nmap=%s point cloud=%s",
            self._out_dir / f"{self._frame_info['keyframe_name']}-dmap-planes.npy",
            self._out_dir / f"{self._frame_info['keyframe_name']}-nmap-planes.npy",
            out_ply_updated,
        )

    def save_updated_maps_and_cloud(self) -> None:
        """Save updated dmap/nmap and refined cloud if enabled."""
        if not self.conf.save_updated_maps or self._out_dir is None:
            return
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._update_maps_and_save_plane_fit()

    def _frame_sfm_uv_and_world(
        self,
        frame_info: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return aligned pixel coordinates, world-space positions, and point IDs for visible SfM points.

        Args:
            frame_info: frame metadata dict from ColmapInterface.get_frame_info
        Returns:
            uv: (N, 2) float pixel coordinates in the depth map grid
            world_pts: (N, 3) world-space 3D positions
            point_ids: (N,) int SfM point IDs, aligned row-for-row with uv and world_pts
        """
        assert self._plane_id_map is not None
        h, w = self._plane_id_map.shape
        _empty = (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
        )

        if self.conf.projection == DepthProjection.EQUIRECTANGULAR:
            R = np.asarray(frame_info["R"], dtype=np.float64)
            t = np.asarray(frame_info["t"], dtype=np.float64)
            uv_parts: list[np.ndarray] = []
            world_parts: list[np.ndarray] = []
            pid_parts: list[np.ndarray] = []
            for img_id in frame_info["sensor_mapping"].values():
                point_ids: list[int] = frame_info["image_infos"][img_id]["point_ids"]
                if not point_ids:
                    continue
                pids_i = np.array(point_ids, dtype=np.int64)
                world_pts_i = self.ci.get_points3d_xyz(point_ids)
                cam_pts_i = world_pts_i @ R.T + t
                uv_i = colmap_interface.spherical_img_from_cam((w, h), cam_pts_i)
                uv_parts.append(uv_i)
                world_parts.append(world_pts_i)
                pid_parts.append(pids_i)
            if not uv_parts:
                return _empty
            return (
                np.concatenate(uv_parts).astype(np.float64),
                np.concatenate(world_parts),
                np.concatenate(pid_parts),
            )
        else:
            image_ids = frame_info["image_ids"]
            if len(image_ids) != 1:
                raise ValueError(
                    "Pinhole projection requires exactly one image per frame, got %d for frame %s"
                    % (len(image_ids), frame_info.get("keyframe_name", "?"))
                )
            image_info = frame_info["image_infos"][image_ids[0]]
            point_ids = image_info["point_ids"]
            if not point_ids:
                return _empty
            pids = np.array(point_ids, dtype=np.int64)
            world_pts = self.ci.get_points3d_xyz(point_ids)
            R = np.asarray(image_info["R"], dtype=np.float64)
            t = np.asarray(image_info["t"], dtype=np.float64)
            cam_pts = world_pts @ R.T + t
            front = cam_pts[:, 2] > 0
            cam_pts = cam_pts[front]
            world_pts = world_pts[front]
            pids = pids[front]
            if cam_pts.size == 0:
                return _empty
            calib_w = int(image_info["width"])
            calib_h = int(image_info["height"])
            K = np.asarray(image_info["K"], dtype=np.float64)
            fx = K[0, 0] * w / calib_w
            fy = K[1, 1] * h / calib_h
            cx = K[0, 2] * w / calib_w
            cy = K[1, 2] * h / calib_h
            u = fx * cam_pts[:, 0] / cam_pts[:, 2] + cx
            v = fy * cam_pts[:, 1] / cam_pts[:, 2] + cy
            valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            return np.column_stack([u[valid], v[valid]]), world_pts[valid], pids[valid]

    @staticmethod
    def refine_plane_by_sfm(
        plane: np.ndarray,
        sfm_points: np.ndarray,
        min_points: int = 3,
        dist_th: float = 0.1,
    ) -> np.ndarray | None:
        """Refine a plane's offset to fit SfM points while keeping the normal fixed.

        Solves the 1-DOF problem: given fixed normal n, find d_new so that n·x + d_new = 0
        for as many SfM points as possible.  The median projection is used for robustness,
        then verified with an inlier count.

        Args:
            plane: (4,) plane equation [nx, ny, nz, d] with n·x + d = 0
            sfm_points: (N, 3) world-space SfM points expected to lie on this plane
            min_points: minimum inlier count required to accept the refined plane
            dist_th: inlier distance threshold in world units
        Returns:
            refined (4,) plane, or None if fewer than min_points inliers after refinement
        """
        if len(sfm_points) < min_points:
            return None
        n = plane[:3].astype(np.float64)
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-8:
            return None
        n = n / n_norm

        projections = sfm_points.astype(np.float64) @ n  # n·x_i for each point
        d_new = -float(np.median(projections))

        if int(np.sum(np.abs(projections + d_new) < dist_th)) < min_points:
            return None

        return np.array([n[0], n[1], n[2], d_new], dtype=np.float32)

    def _planes_below_count_thresholds(self, min_count: int, min_sfm_points: int) -> set[int]:
        """Return the set of pids whose pixel count < ``min_count`` or SfM count < ``min_sfm_points``."""
        if self._assigned is None or not self._planes:
            return set()
        n_planes = len(self._planes)

        # np.bincount is the dedicated C path for non-negative-int histograms and is
        # dramatically faster than np.add.at on frame-sized arrays. Mask -1 first since
        # bincount rejects negative values.
        assigned = self._assigned
        valid_pids = assigned[assigned >= 0]
        if valid_pids.size:
            pixel_counts = np.bincount(valid_pids, minlength=n_planes)
        else:
            pixel_counts = np.zeros(n_planes, dtype=np.intp)

        sfm_counts = np.zeros(n_planes, dtype=np.intp)
        for pid, ids in self._plane_sfm_point_ids.items():
            if ids is None:
                continue
            p = int(pid)
            if 0 <= p < n_planes:
                sfm_counts[p] = len(ids)

        below = (pixel_counts < min_count) | (sfm_counts < min_sfm_points)
        return set(np.flatnonzero(below).tolist())

    def _estimate_plane_occupancy(self, pid: int, cell_size: float) -> float:
        """Return the 2D in-plane occupancy ratio for plane ``pid``'s 3D inliers.

        Projects the inlier 3D points to a 2D coordinate frame on the plane (via PCA on
        the centered inliers; the two largest singular vectors span the plane), bins them
        into cells of ``cell_size`` (in colmap units), and returns
        ``occupied_cells / bbox_cells`` in ``[0, 1]``. Returns ``0.0`` for planes with
        fewer than 3 inliers (insufficient evidence).
        """
        if self._flat_points is None or self._assigned is None or pid < 0 or pid >= len(self._planes) or cell_size <= 0:
            return 0.0
        inlier_idx = np.where(self._assigned == pid)[0]
        if inlier_idx.size < 3:
            return 0.0
        pts = self._flat_points[inlier_idx].astype(np.float64, copy=False)
        centered = pts - pts.mean(axis=0)

        # Project onto the plane (zero out the normal component) so the subsequent SVD
        # picks two truly in-plane axes. Without this, when inliers form a thin strip,
        # SVD's vt[1] can drift to the off-plane (normal) direction whenever the
        # perpendicular in-plane variance falls below the off-plane (dist_th-bounded)
        # noise — collapsing the bbox and yielding spurious occupancy ~ 1.0.
        n = np.asarray(self._planes[pid][:3], dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-12:
            return 0.0
        n = n / n_norm
        in_plane = centered - (centered @ n)[:, None] * n

        try:
            _, _, vt = np.linalg.svd(in_plane, full_matrices=False)
        except np.linalg.LinAlgError:
            return 0.0
        e1 = vt[0]
        e2 = vt[1]
        u = in_plane @ e1
        v = in_plane @ e2
        iu = np.floor(u / cell_size).astype(np.int64)
        iv = np.floor(v / cell_size).astype(np.int64)
        bbox_w = int(iu.max() - iu.min() + 1)
        bbox_h = int(iv.max() - iv.min() + 1)
        bbox_cells = max(1, bbox_w * bbox_h)
        occupied = np.unique(np.column_stack([iu, iv]), axis=0).shape[0]
        return float(occupied) / float(bbox_cells)

    def _estimate_plane_coherence(self, pid: int, step_ratio: float) -> float:
        """Return the fraction of interior inlier pixels whose worst 4-conn neighbor step stays within ``step_ratio`` x the geometric prediction.

        For two image-adjacent inlier pixels lying on a real planar surface, the expected
        3D distance between their back-projected points is ``d_mean * dtheta / cos(theta_plane)``,
        where ``dtheta`` is the angular spacing between their view rays and ``theta_plane`` is
        the angle between the plane normal and the average ray. Pixels whose worst incident
        edge exceeds ``step_ratio`` times that prediction signal a depth discontinuity —
        characteristic of spurious planes fitted through noisy / multi-surface depths.

        The mask is eroded by 2 pixels (8-connected) before testing so the score reflects the
        plane's bulk, not boundary pixels where depth-map smoothing and RANSAC tolerance
        leakage manufacture spurious bad edges. Returns ``0.0`` when the interior has fewer
        than 64 pixels — very thin planes are not the target use case.

        Aggregation is per-pixel MAX over the 4-connected incident edges: a pixel is "bad"
        if any one of its (up to 4) in-plane neighbors fails the step test. This amplifies
        localized discontinuities that edge-mean aggregation would dilute.

        Camera-model-agnostic: ray directions are derived from ``(p - c)`` so equirectangular,
        pinhole, and fisheye frames all use the same code path. Returns ``0.0`` for planes
        with too few interior pixels / valid pairs to be statistically meaningful.
        """
        if (
            self._plane_id_map is None
            or self._flat_points is None
            or self._frame_info is None
            or pid < 0
            or pid >= len(self._planes)
            or step_ratio <= 1.0
        ):
            return 0.0

        W = self._plane_id_map.shape[1]

        # 2-pixel 8-connected erosion (5x5 ones kernel cached at module scope).
        mask_uint8 = (self._plane_id_map == pid).astype(np.uint8)
        mask_test = cv2.erode(mask_uint8, _COHERENCE_ERODE_KERNEL).astype(bool, copy=False)
        n_interior = int(mask_test.sum())
        if n_interior < 64:
            return 0.0

        h_pairs = mask_test[:, :-1] & mask_test[:, 1:]
        v_pairs = mask_test[:-1, :] & mask_test[1:, :]

        # Endpoint flat indices via np.nonzero + arithmetic -- avoids the HxW int64
        # arange that the previous version materialized just for fancy indexing.
        hr, hc = np.nonzero(h_pairs)
        ha = hr * W + hc
        hb = ha + 1
        vr, vc = np.nonzero(v_pairs)
        va = vr * W + vc
        vb = va + W
        a_idx = np.concatenate([ha, va])
        b_idx = np.concatenate([hb, vb])
        if a_idx.size < 16:
            return 0.0

        pts = self._flat_points
        p_a = pts[a_idx].astype(np.float64, copy=False)
        p_b = pts[b_idx].astype(np.float64, copy=False)

        c = np.asarray(self._frame_info["c"], dtype=np.float64)
        n = np.asarray(self._planes[pid][:3], dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        if n_norm < 1e-12:
            return 0.0
        n = n / n_norm

        r_a = p_a - c
        r_b = p_b - c
        da = np.linalg.norm(r_a, axis=1)
        db = np.linalg.norm(r_b, axis=1)
        valid = (da > 1e-9) & (db > 1e-9)
        if int(valid.sum()) < 16:
            return 0.0

        # Compute per-pair quantities on the full set (floor da/db to skip div-by-zero) and
        # AND `valid` into the final bad-edge flag -- avoids the boolean-index copies that
        # the previous version made for r_a_v / r_b_v / d_obs_v / d_mean_v.
        da_safe = np.maximum(da, 1e-9)
        db_safe = np.maximum(db, 1e-9)
        r_a_unit = r_a / da_safe[:, None]
        r_b_unit = r_b / db_safe[:, None]
        d_obs = np.linalg.norm(p_a - p_b, axis=1)
        d_mean = 0.5 * (da_safe + db_safe)

        cos_dtheta = np.clip(np.einsum("ij,ij->i", r_a_unit, r_b_unit), -1.0, 1.0)
        dtheta = np.arccos(cos_dtheta)

        # Plane-orientation foreshortening; floored to avoid blowup at grazing angles.
        r_mid = r_a_unit + r_b_unit
        r_mid_norm = np.maximum(np.linalg.norm(r_mid, axis=1), 1e-12)
        cos_plane = np.maximum(np.abs(r_mid @ n) / r_mid_norm, 0.1)

        expected = np.maximum(d_mean * dtheta / cos_plane, 1e-9)
        bad_edge = (d_obs > step_ratio * expected) & valid
        if not np.any(bad_edge):
            return 1.0

        # Per-pixel MAX > step_ratio  <=>  any incident edge has d_obs > step_ratio * expected.
        # All endpoint indices are guaranteed to lie in mask_test (pairs were built from it),
        # so the count of unique bad endpoints is exactly the original `bad & mask_test`
        # population -- no HxW pixel_max accumulation needed.
        bad_count = int(np.unique(np.concatenate([a_idx[bad_edge], b_idx[bad_edge]])).size)

        return 1.0 - bad_count / n_interior

    def _fill_unassigned_near_planes(self) -> None:
        """Assign unassigned valid pixels that lie within ``gap_fill_max_px`` of an existing plane mask and are 3D-consistent with that (image-space-nearest) plane.

        Targets the zig-zag boundaries left by the block-grid initialization: pixels orphaned
        between blocks that are clearly on a neighboring plane but missed by RANSAC. Each
        candidate is matched to the plane whose mask is geometrically nearest in the image
        (via :func:`cv2.distanceTransformWithLabels`), then must independently pass a tight
        3D consistency check (``dist_th * gap_fill_dist_factor`` and normal-angle threshold).
        The image-space leash plus the 3D check together prevent leakage into far-away planes
        or across depth discontinuities.

        Single O(N) distance-transform pass + one vectorized 3D check; no per-plane loop.
        """
        if (
            self._plane_id_map is None
            or self._assigned is None
            or self._valid_map is None
            or self._flat_points is None
            or self._flat_normals is None
            or not self._planes
        ):
            return

        max_px = int(self.conf.gap_fill_max_px)
        if max_px <= 0:
            return

        inlier_mask_2d = self._plane_id_map >= 0
        if not np.any(inlier_mask_2d):
            return

        # dt_src: 0 at inliers, 1 elsewhere -> dist measures from each non-inlier to nearest inlier.
        dt_src = (~inlier_mask_2d).astype(np.uint8)
        dist_img, labels = cv2.distanceTransformWithLabels(dt_src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)

        max_label = int(labels.max())
        if max_label <= 0:
            return
        label_to_plane = np.full(max_label + 1, -1, dtype=np.int32)
        label_to_plane[labels[inlier_mask_2d]] = self._plane_id_map[inlier_mask_2d]

        candidate_mask = ~inlier_mask_2d & self._valid_map & (dist_img > 0) & (dist_img <= float(max_px))
        if not np.any(candidate_mask):
            return

        H, W = self._plane_id_map.shape
        flat_idx = np.arange(H * W, dtype=np.int64).reshape(H, W)
        cand_flat = flat_idx[candidate_mask]
        proposed = label_to_plane[labels[candidate_mask]]

        valid_proposal = proposed >= 0
        if not np.any(valid_proposal):
            return
        cand_flat = cand_flat[valid_proposal]
        proposed = proposed[valid_proposal]

        plane_arr = np.asarray(self._planes, dtype=np.float64)  # (P, 4)
        p_norms = np.linalg.norm(plane_arr[:, :3], axis=1, keepdims=True)
        p_normals = plane_arr[:, :3] / np.maximum(p_norms, 1e-12)
        p_offsets = plane_arr[:, 3]

        sel_normals = p_normals[proposed]
        sel_offsets = p_offsets[proposed]

        pts = self._flat_points[cand_flat].astype(np.float64, copy=False)
        nms = self._flat_normals[cand_flat].astype(np.float64, copy=False)

        dist_to_plane = np.abs(np.einsum("ij,ij->i", pts, sel_normals) + sel_offsets)
        cos_normal = np.abs(np.einsum("ij,ij->i", nms, sel_normals))

        cos_th = float(np.cos(np.deg2rad(self.conf.normal_angle_deg)))
        fill_dist_th = float(self.conf.dist_th) * float(self.conf.gap_fill_dist_factor)

        consistent = (dist_to_plane <= fill_dist_th) & (cos_normal >= cos_th)
        n_added = int(consistent.sum())
        if n_added == 0:
            return

        accept_idx = cand_flat[consistent]
        accept_pid = proposed[consistent].astype(np.int32, copy=False)

        # _assigned and _plane_id_map share the same buffer (reshape view), so this updates both.
        self._assigned[accept_idx] = accept_pid
        if self._colors is not None and self._palette is not None and self._palette.shape[0] > 0:
            self._colors[accept_idx] = self._palette[accept_pid]

        logger.debug(
            "fill_unassigned_near_planes: added=%d (max_px=%d, dist_th=%.4f, factor=%.2f)",
            n_added,
            max_px,
            float(self.conf.dist_th),
            float(self.conf.gap_fill_dist_factor),
        )

    def remove_planes(self, pids_to_remove: Iterable[int]) -> None:
        """Drop the specified plane ids and reindex survivors.

        Updates ``self._planes``, ``self._palette``, ``self._plane_sfm_point_ids`` to keep
        only survivors with new contiguous pids ``[0, n_kept)``. Rewrites
        ``self._assigned`` / ``self._plane_id_map`` in place via a LUT (they share a
        buffer). Rebuilds ``self._colors`` from the trimmed palette.
        """
        if not self._planes or self._assigned is None or self._palette is None or self._colors is None:
            return
        n_planes = len(self._planes)
        if n_planes == 0:
            return
        drop = {int(pid) for pid in pids_to_remove if 0 <= int(pid) < n_planes}
        if not drop:
            return

        keep = np.array([pid not in drop for pid in range(n_planes)], dtype=bool)
        n_kept = int(keep.sum())

        new_pids = np.full(n_planes, -1, dtype=np.int32)
        new_pids[keep] = np.arange(n_kept, dtype=np.int32)

        valid = self._assigned >= 0
        safe_idx = np.where(valid, self._assigned, 0)
        self._assigned[:] = np.where(valid, new_pids[safe_idx], -1)

        keep_indices = np.where(keep)[0]
        self._planes = [self._planes[int(i)] for i in keep_indices]
        new_sfm: dict[int, np.ndarray] = {}
        for old_pid in keep_indices.tolist():
            old_ids = self._plane_sfm_point_ids.get(int(old_pid))
            if old_ids is not None:
                new_sfm[int(new_pids[int(old_pid)])] = old_ids
        self._plane_sfm_point_ids = new_sfm
        self._palette = self._palette[keep_indices]

        self._colors[:] = 0
        valid_after = self._assigned >= 0
        if np.any(valid_after):
            self._colors[valid_after] = self._palette[self._assigned[valid_after]]

        logger.debug("remove_planes: dropped %d/%d planes", n_planes - n_kept, n_planes)

    def filter_planes(
        self,
        min_count: int,
        min_sfm_points: int = 0,
        min_occupancy: float = 0.2,
        min_coherence: float = 0.0,
        coherence_step_ratio: float = 3.0,
    ) -> None:
        """Drop planes that fail the support / occupancy / coherence thresholds and reindex survivors.

        Three-stage pruning:
          1. Cheap count check — drop pids whose pixel count is below ``min_count`` or whose
             SfM-point count is below ``min_sfm_points``.
          2. For survivors, run :meth:`_estimate_plane_occupancy` and drop any whose 3D
             in-plane occupancy ratio is below ``min_occupancy``.
          3. For the remaining survivors, run :meth:`_estimate_plane_coherence` and drop any
             whose adjacency-coherence score is below ``min_coherence``.
        All stages add to a single removal set, then :meth:`remove_planes` does the reindex
        pass. The occupancy stage is skipped when its threshold or cell size is non-positive;
        the coherence stage is skipped when ``min_coherence <= 0``.
        """
        if not self._planes:
            return
        n_planes = len(self._planes)

        count_drops: set[int] = self._planes_below_count_thresholds(min_count, min_sfm_points)

        cell_size = float(self.conf.plane_3d_occupancy_cell_size)
        occ_drops: dict[int, float] = {}
        if cell_size > 0.0 and min_occupancy > 0.0:
            for pid in range(n_planes):
                if pid in count_drops:
                    continue
                occ = self._estimate_plane_occupancy(pid, cell_size)
                if occ < min_occupancy:
                    occ_drops[pid] = occ

        coh_drops: dict[int, float] = {}
        if min_coherence > 0.0:
            for pid in range(n_planes):
                if pid in count_drops or pid in occ_drops:
                    continue
                coh = self._estimate_plane_coherence(pid, coherence_step_ratio)
                if coh < min_coherence:
                    coh_drops[pid] = coh

        logger.debug(
            "filter_planes: input=%d, count-stage dropped=%d %s, occupancy-stage dropped=%d %s, "
            "coherence-stage dropped=%d %s "
            "(min_count=%d, min_sfm_points=%d, min_occupancy=%.3f, cell_size=%.4f, "
            "min_coherence=%.3f, step_ratio=%.2f)",
            n_planes,
            len(count_drops),
            sorted(count_drops),
            len(occ_drops),
            [(pid, round(occ, 3)) for pid, occ in sorted(occ_drops.items())],
            len(coh_drops),
            [(pid, round(coh, 3)) for pid, coh in sorted(coh_drops.items())],
            int(min_count),
            int(min_sfm_points),
            min_occupancy,
            cell_size,
            min_coherence,
            coherence_step_ratio,
        )

        to_remove: set[int] = count_drops | set(occ_drops.keys()) | set(coh_drops.keys())
        if to_remove:
            self.remove_planes(to_remove)

    def refine_planes_by_sfm(self, frame_info: dict[str, Any]) -> None:
        """Refine each plane's offset in-place to align with visible SfM 3D points.

        Uses self._planes and self._plane_id_map, which must be set by run_clustering first.
        For each plane index, collects the SfM points whose pixel projection falls on pixels
        labelled with that plane's index, then calls refine_plane_by_sfm.
        Planes with insufficient SfM support are left unchanged.

        Args:
            frame_info: frame metadata dict from ColmapInterface.get_frame_info
            min_points: minimum inlier count passed to refine_plane_by_sfm
            dist_th: inlier distance threshold passed to refine_plane_by_sfm
        """
        if not self._planes or self._plane_id_map is None:
            return

        keyframe_name = frame_info.get("keyframe_name", "?")
        h, w = self._plane_id_map.shape
        uv, world_pts, sfm_pids = self._frame_sfm_uv_and_world(frame_info)
        if uv.shape[0] == 0:
            logger.debug("Frame %s: no SfM points available for plane refinement", keyframe_name)
            return

        u_int = np.round(uv[:, 0]).astype(np.intp)
        v_int = np.round(uv[:, 1]).astype(np.intp)
        in_bounds = (u_int >= 0) & (u_int < w) & (v_int >= 0) & (v_int < h)
        u_int = u_int[in_bounds]
        v_int = v_int[in_bounds]
        world_pts = world_pts[in_bounds]
        sfm_pids = sfm_pids[in_bounds]

        labels = self._plane_id_map[v_int, u_int]
        assigned = labels >= 0
        world_pts = world_pts[assigned]
        sfm_pids = sfm_pids[assigned]
        labels = labels[assigned]

        min_points: int = self.conf.sfm_refinement_min_points
        dist_th: float = self.conf.sfm_refinement_dist_th

        for plane_idx in range(len(self._planes)):
            mask = labels == plane_idx
            pts = world_pts[mask]
            self._plane_sfm_point_ids[plane_idx] = sfm_pids[mask]
            if pts.shape[0] == 0:
                continue
            result = self.refine_plane_by_sfm(self._planes[plane_idx], pts, min_points=min_points, dist_th=dist_th)
            if result is not None:
                self._planes[plane_idx] = result
                logger.debug("Frame %s: refined plane %d with %d SfM points", keyframe_name, plane_idx, pts.shape[0])


def orient_normals_to_camera(points: np.ndarray, normals: np.ndarray, cam_center: np.ndarray) -> np.ndarray:
    """Flip normals to face the camera center."""
    view = cam_center[None, :] - points
    flip = np.sum(normals * view, axis=1) < 0
    normals = normals.copy()
    normals[flip] *= -1.0
    return normals


def plane_from_points(points: np.ndarray) -> np.ndarray | None:
    """Fit a plane to points using SVD; returns [nx, ny, nz, d]."""
    if points.shape[0] < 3:
        return None
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n = vt[-1]
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-6:
        return None
    n = n / n_norm
    d = -np.dot(n, centroid)
    return np.array([n[0], n[1], n[2], d], dtype=np.float32)


def orient_plane_to_camera(plane: np.ndarray, cam_center: np.ndarray, ref_point: np.ndarray) -> np.ndarray:
    """Flip plane so its normal faces the camera center."""
    n = plane[:3]
    if np.dot(n, cam_center - ref_point) < 0:
        plane = plane.copy()
        plane[:3] *= -1
        plane[3] *= -1
    return plane


def ransac_plane(
    points: np.ndarray,
    normals: np.ndarray,
    indices: np.ndarray,
    iterations: int,
    dist_th: float,
    cos_th: float,
    cam_center: np.ndarray | None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Estimate a plane with RANSAC using distance and normal constraints.
    Uses batched hypothesis evaluation for speed (vectorized distance/angle checks)."""
    if indices.size < 3:
        return None, np.zeros(0, dtype=np.int32)
    if rng is None:
        rng = np.random.default_rng()
    n_region = indices.size
    pts_region = np.ascontiguousarray(points[indices], dtype=np.float32)
    nrm_region = np.ascontiguousarray(normals[indices], dtype=np.float32)
    best_count = 0
    best_n: np.ndarray | None = None
    best_inlier_mask: np.ndarray | None = None
    batch_size = 256
    max_matrix_elems = 2_000_000
    batches_without_improvement = 0
    n_iter = 0
    while n_iter < iterations:
        current_batch = min(batch_size, iterations - n_iter)
        sample_idx = rng.integers(0, n_region, size=(current_batch, 3))
        p0 = pts_region[sample_idx[:, 0]]
        p1 = pts_region[sample_idx[:, 1]]
        p2 = pts_region[sample_idx[:, 2]]
        v1 = p1 - p0
        v2 = p2 - p0
        n_batch = np.cross(v1, v2, axis=1).astype(np.float32)
        n_norm = np.linalg.norm(n_batch, axis=1, keepdims=True)
        valid = n_norm.ravel() >= 1e-6
        n_batch = n_batch / np.maximum(n_norm, 1e-6)
        d_batch = -np.einsum("bi,bi->b", n_batch, p0).astype(np.float32)
        if cam_center is not None:
            cam = np.asarray(cam_center, dtype=np.float32)
            dot = (n_batch * (cam - p0)).sum(axis=1)
            flip = dot < 0
            n_batch[flip] *= -1
            d_batch[flip] *= -1
        counts = np.zeros(current_batch, dtype=np.int32)
        max_chunk = max(1, max_matrix_elems // current_batch)
        for chunk_start in range(0, n_region, max_chunk):
            chunk_end = min(n_region, chunk_start + max_chunk)
            pts_chunk = pts_region[chunk_start:chunk_end]
            nrm_chunk = nrm_region[chunk_start:chunk_end]
            dist = np.abs(pts_chunk @ n_batch.T + d_batch)
            align = (nrm_chunk @ n_batch.T) >= cos_th
            counts += ((dist <= dist_th) & align).sum(axis=0, dtype=np.int32)
        counts = np.where(valid, counts, -1)
        best_in_batch = int(np.argmax(counts))
        if valid[best_in_batch] and counts[best_in_batch] > best_count:
            best_count = int(counts[best_in_batch])
            best_n = n_batch[best_in_batch].copy()
            best_dist = np.abs(pts_region @ best_n + d_batch[best_in_batch])
            best_align = (nrm_region @ best_n) >= cos_th
            best_inlier_mask = (best_dist <= dist_th) & best_align
            batches_without_improvement = 0
            if best_count == n_region:
                break
        else:
            batches_without_improvement += 1
            if batches_without_improvement >= 2:
                break
        n_iter += current_batch
    if best_count < 3 or best_n is None or best_inlier_mask is None:
        return None, np.zeros(0, dtype=np.int32)
    best_inliers = indices[best_inlier_mask]
    plane = plane_from_points(points[best_inliers])
    if plane is None:
        return None, np.zeros(0, dtype=np.int32)
    if cam_center is not None:
        plane = orient_plane_to_camera(plane, cam_center, points[best_inliers[0]])
    return plane, best_inliers


def run_plane_clustering(frame_id: int, ci: colmap_interface.ColmapInterface, conf: PlaneClusterConfig) -> None:
    """Run plane clustering and write outputs based on config flags."""
    # convert thresholds given in metric_scale to colmap (not necessarily metric)'s scale
    if not np.isfinite(conf.metric_scale) or conf.metric_scale <= 0.0:
        raise ValueError(f"conf.metric_scale must be a finite positive value, got {conf.metric_scale!r}")
    conf.dmin = conf.dmin / conf.metric_scale
    conf.dmax = conf.dmax / conf.metric_scale
    conf.dist_th = conf.dist_th / conf.metric_scale
    conf.merge_dist = conf.merge_dist / conf.metric_scale
    conf.metric_scale = 1.0

    pc = PlaneClustering(ci, conf)
    plane_id_map_, planes, plane_sfm_ids = pc.run(frame_id)
    if not planes:
        logger.warning("No planes found with current thresholds.")
        return
    with pc._phase("save"):
        pc.save_overlay_image()
        pc.save_colorized_cloud()
        pc.save_sfm_planes_cloud()
        pc.save_statistics()
        pc.save_updated_maps_and_cloud()
        pc.save_plane_data()
        pc.save_plane_errors()
    pc._log_phase_summary()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plane clustering evaluation script.")
    parser.add_argument("--dataset", "-d", type=Path, required=True, help="Dataset root folder.")
    parser.add_argument("--frame-idx", type=int, default=None, help="Frame index to load from COLMAP.")
    parser.add_argument(
        "--colmap-folder",
        type=Path,
        default=Path("sparse"),
        help="COLMAP sparse folder relative to dataset.",
    )
    parser.add_argument(
        "--image-folder",
        type=Path,
        default=Path("images"),
        help="Keyframe image folder relative to dataset.",
    )
    parser.add_argument(
        "--dmap-folder",
        type=Path,
        default=Path("dmaps"),
        help="Depthmap folder relative to dataset.",
    )
    parser.add_argument(
        "--metric-scale",
        type=float,
        default=1.0,
        help="Used to scale given metric plane clustering thresholds to colmap (not necessarily metric) units. Default: 1.0.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("planes"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers", type=int, default=None, help="Worker threads for per-frame parallelism (default: CPU count)."
    )
    parser.add_argument(
        "--projection", type=DepthProjection, default=DepthProjection.PINHOLE, help="Depth projection type."
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output for timing.")
    parser.add_argument("--save-overlay", action="store_true", help="enables save_overlay_image.")
    args = parser.parse_args()
    conf = PlaneClusterConfig(
        dataset=args.dataset,
        dmap_folder=args.dmap_folder,
        metric_scale=args.metric_scale,
        out_dir=args.out_dir,
        save_colorized_cloud=True,
        save_statistics=False,
        save_overlay_image=args.save_overlay,
        save_updated_maps=True,
        save_plane_data=True,
        save_plane_errors=True,
        projection=args.projection,
        seed=args.seed,
        verbose=args.verbose,
    )

    np.random.seed(args.seed)

    if args.colmap_folder.is_absolute():
        colmap_folder = args.colmap_folder
    else:
        colmap_folder = (args.dataset / args.colmap_folder).resolve()

    if args.projection == DepthProjection.EQUIRECTANGULAR:
        image_folder = Path("images_cubemap")
        panorama_folder = args.image_folder
    else:
        image_folder = args.image_folder
        panorama_folder = None

    logger.info("config:\n%s", conf.model_dump_json(indent=2))

    ci = colmap_interface.ColmapInterface(
        workfolder=conf.dataset,
        model_path=colmap_folder,
        image_folder=image_folder,
        panorama_folder=panorama_folder,
        metric_scale=1.0,
    )

    frame_ids = ci.frame_ids()
    if args.frame_idx is not None:
        if args.frame_idx < 0 or args.frame_idx >= len(frame_ids):
            raise ValueError(f"Frame index {args.frame_idx} out of range [0, {len(frame_ids)})")
        frame_id = frame_ids[args.frame_idx]
        run_plane_clustering(frame_id=frame_id, ci=ci, conf=conf)
    else:
        ParallelExecutor(max_workers=args.workers).run_in_parallel_no_return(
            run_plane_clustering,
            frame_ids,
            progress_desc="plane clustering",
            ci=ci,
            conf=conf,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
