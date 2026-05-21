import argparse
import itertools
import logging
import pickle
import threading
import time
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import cv2
import numpy as np

if TYPE_CHECKING:
    from . import colmap_interface as colmap_interface
    from . import depth_data as depth_data
    from . import mask_utils as mask_utils
    from . import utils as utils
    from .depth_data import DepthData
    from .depth_data import DepthDataCache
    from .mvs_interface import SceneInterface
    from .parallel_executor import ParallelExecutor
    from .plane_clustering import PlaneClusterConfig
    from .plane_clustering import PlaneClustering
    from .plane_clustering import orient_plane_to_camera
    from .plane_clustering import plane_from_points
    from .plane_clustering import ransac_plane
    from .progress_logger import ProgressLogger
else:
    try:
        from . import colmap_interface
        from . import depth_data
        from . import mask_utils as mask_utils
        from . import utils
        from .depth_data import DepthData
        from .depth_data import DepthDataCache
        from .mvs_interface import SceneInterface
        from .parallel_executor import ParallelExecutor
        from .plane_clustering import PlaneClusterConfig
        from .plane_clustering import PlaneClustering
        from .plane_clustering import orient_plane_to_camera
        from .plane_clustering import plane_from_points
        from .plane_clustering import ransac_plane
        from .progress_logger import ProgressLogger

    except ImportError:  # Allow running as a script without package context
        import colmap_interface
        import depth_data
        import mask_utils
        import utils
        from depth_data import DepthData
        from depth_data import DepthDataCache
        from mvs_interface import SceneInterface
        from parallel_executor import ParallelExecutor
        from plane_clustering import PlaneClusterConfig
        from plane_clustering import PlaneClustering
        from plane_clustering import orient_plane_to_camera
        from plane_clustering import plane_from_points
        from plane_clustering import ransac_plane
        from progress_logger import ProgressLogger

logger = logging.getLogger(__name__)

# Canonical definition lives in colmap_interface (alongside projection helpers).
DepthProjection = colmap_interface.DepthProjection

MAX_INLIER_SAMPLE_POINTS = 500


@dataclass
class FusionConfig:
    dataset: Path
    colmap_folder: Path
    image_folder: Path
    out_folder: Path
    out_file: Path
    dmap_folder: Path
    out_pts: Path
    metric_scale: float = 1.0
    dmin: float = 0.1
    dmax: float = 10.0
    depth_var_th: float = 0.04
    n_validity_th: int = 2
    n_neighbors: int = 8
    max_workers: int = 12
    step_size: int = 2
    export_ply: bool = True
    verbose: bool = False
    projection: DepthProjection = DepthProjection.EQUIRECTANGULAR

    # set for the case where we have a binary mask
    mask_folder: Path | None = None
    # set for the case where we have classification results and labels as pixel values
    # ignore_mask_ids stores the values to be zeroed while extracting a mask
    segmentation_folder: Path | None = None
    ignore_mask_ids: list[int] = field(default_factory=list)

    # 0 = unlimited (all in memory). If >0, LRU cache with pinning so results match unlimited.
    max_cache_frames: int = 300

    plane_refinement_enabled: bool = False

    # Per-frame plane clustering parameters. Fields shared with FusionConfig
    # (dataset, dmap_folder, out_dir, metric_scale, dmin, dmax, projection,
    # verbose) are overridden from the parent config in
    # ValidationManager.run_plane_clustering();
    plane_clustering: PlaneClusterConfig = field(
        default_factory=lambda: PlaneClusterConfig(
            dataset=Path(),
            dmap_folder=Path(),
            out_dir=Path(),
        )
    )

    # plane refinement parameters
    plane_refinement_merge_angle_deg: float = 5
    plane_refinement_merge_dist: float = 0.05
    plane_refinement_plane_dist_th: float = 0.05
    plane_refinement_min_inliers: int = 100
    plane_refinement_min_overlap_ratio: float = 0.5
    plane_refinement_min_overlap_points: int = 100
    plane_refinement_max_center_dist_m: float = 2.0
    plane_refinement_max_camera_dist_m: float = 3.0
    plane_refinement_max_point_move_m: float = 0.5
    plane_refinement_max_chunk_distance_m: float = 5.0
    filter_unassigned_pixels: bool = False
    filter_outlier_planes: bool = False
    save_refined_clouds: bool = False
    use_group_colors: bool = False

    # cross-frame plane merge parameters
    plane_merge_enabled: bool = True
    plane_merge_normal_angle_deg: float = 5.0
    plane_merge_min_shared_points: int = 10
    plane_merge_max_group_frames: int = 80
    plane_merge_sfm_min_points: int = 10
    plane_merge_sfm_dist_th: float = 0.1  # metric units, scaled by metric_scale at use
    plane_merge_keep_only_planes: bool = False  # for the merged cloud save: drop pixels not labelled to any plane
    sfm_plane_assignment_dist_th: float = 0.05  # metric units, scaled by metric_scale at use

    log_level: int = logging.INFO


@dataclass
class PlaneEntry:
    fid: int
    pid: int
    plane: np.ndarray  # (4,) world-frame [nx, ny, nz, d]
    sfm_point_ids: np.ndarray  # (N,) int64
    n_pixels: int


def _build_hsv_palette(n: int, seed: int, sat_range: tuple[float, float], val_range: tuple[float, float]) -> np.ndarray:
    """Generate ``n`` distinct uint8 RGB colors with random hues.

    ``sat_range`` / ``val_range`` clamp the HSV saturation/value bands so callers can
    pick "bright saturated" vs "dark saturated" looks (so e.g. grouped planes are
    bright while singletons are darker but still individually distinguishable).
    """
    rng = np.random.default_rng(seed)
    if n <= 0:
        return np.zeros((0, 3), dtype=np.uint8)
    hues = rng.random(n)
    sats = rng.uniform(sat_range[0], sat_range[1], size=n)
    vals = rng.uniform(val_range[0], val_range[1], size=n)
    h6 = (hues % 1.0) * 6.0
    sector = np.floor(h6).astype(np.int64) % 6
    f = h6 - np.floor(h6)
    p = vals * (1.0 - sats)
    q = vals * (1.0 - sats * f)
    t = vals * (1.0 - sats * (1.0 - f))
    rgb = np.empty((n, 3), dtype=np.float64)
    cases = [(vals, t, p), (q, vals, p), (p, vals, t), (p, q, vals), (t, p, vals), (vals, p, q)]
    for case_id, (r_, g_, b_) in enumerate(cases):
        mask = sector == case_id
        rgb[mask, 0] = r_[mask]
        rgb[mask, 1] = g_[mask]
        rgb[mask, 2] = b_[mask]
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


class ValidationManager:
    def __init__(self, ci: colmap_interface.ColmapInterface, conf: FusionConfig) -> None:
        self.ci: colmap_interface.ColmapInterface = ci
        self.conf = conf
        self.depthdata_folder = conf.out_folder / "depthdata"
        self.depthdata_folder.mkdir(parents=True, exist_ok=True)
        self._depthdata_cache = DepthDataCache(
            self.depthdata_folder,
            max_frames=conf.max_cache_frames,
        )

        self.map_w = 0  # width of the depth map (panorama width for equirect, image width for pinhole)
        self.map_h = 0  # height of the depth map (panorama height for equirect, image height for pinhole)
        self.face_id_map: np.ndarray | None = None  # for each dmap pixel, the sub-image (face) id that sees it

        self._plane_registry: list[PlaneEntry] = []
        self._plane_registry_lock = threading.Lock()

    def _init_one_frame(self, fid: int, init_normals: bool = False) -> bool:
        """Initialize depth data for one frame. Saves to disk; skips if already cached or dmap is missing."""
        frame_info = self.ci.get_frame_info(fid)
        dd = DepthData(frame_info)
        pkl_path = dd.filename(self.depthdata_folder)
        try:
            pkl_path.with_suffix(pkl_path.suffix + ".tmp").unlink(missing_ok=True)
        except OSError:
            pass
        if pkl_path.exists():
            try:
                with open(pkl_path, "rb") as f:
                    pickle.load(f)
            except (EOFError, pickle.UnpicklingError) as exc:
                logger.warning(
                    "Corrupt depthdata for frame %d after interrupted save, rebuilding: %s",
                    fid,
                    exc,
                )
                try:
                    pkl_path.unlink(missing_ok=True)
                except OSError as unlink_exc:
                    logger.warning("Could not remove corrupt pickle %s: %s", pkl_path, unlink_exc)
                DepthData.purge_depthdata_markers(self.depthdata_folder, fid)
            else:
                return True
        dmap_path = self.conf.dmap_folder / f"{dd.image_name()}.npy"
        if not dmap_path.exists():
            return False
        neighbor_frame_ids = self.ci.get_frame_neighbors(fid)
        if len(neighbor_frame_ids) < 2:
            logger.warning("Not enough neighbors for frame %s", fid)
            return False
        dmap = np.load(dmap_path)
        depth_data.warn_dmap_shape_mismatch(self.conf.projection, frame_info, dmap.shape)

        h, w = dmap.shape
        keyframe_mask = self.ci.get_keyframe_mask(fid, w, h)

        if init_normals:
            nmap = utils.estimate_normal_map_gradient(frame_info, dmap, self.conf.projection)
        else:
            nmap = None

        dd.set(dmap, nmap, keyframe_mask, neighbor_frame_ids)
        dd.save(self.depthdata_folder)
        return True

    def init(self, init_normals: bool = False) -> None:
        frame_ids = self.ci.frame_ids()
        parallel_executor = ParallelExecutor(max_workers=self.conf.max_workers)
        results = parallel_executor.run_in_parallel(
            self._init_one_frame,
            item_list=frame_ids,
            progress_desc="Initializing depthdata",
            init_normals=init_normals,
        )

        # only add frames that were successfully initialized
        for fid, result in zip(frame_ids, results):
            if result is True:
                self._depthdata_cache.add(fid, None)

        # Set map_w/map_h from any frame with depth data.
        try:
            for fid in self._depthdata_cache.known_frame_ids():
                dd = self.get_depth_data(fid)
                if dd is not None and dd.dmap is not None:
                    self.map_w = dd.w()
                    self.map_h = dd.h()
                    break
        finally:
            self._depthdata_cache.unpin_thread()

        if self.map_w == 0 or self.map_h == 0:
            raise ValueError("Depth map dimensions are not set")

        self.compute_frame_to_face_id_mapping()

    def compute_frame_to_face_id_mapping(self) -> None:
        """For each dmap pixel, record which sub-image (face) sees it.

        Equirectangular: project each panorama ray into every face camera and pick
        the first hit. Same map for all frames (single shared rig).

        Pinhole: there is only one sub-image, so the map is uniformly 0.
        """
        frame_info = self.ci.get_frame_info(self.ci.frame_ids()[0])
        image_ids = frame_info["image_ids"]
        if len(image_ids) == 0:
            raise ValueError("No images found in the first frame")

        if self.conf.projection != DepthProjection.EQUIRECTANGULAR:
            self.face_id_map = np.zeros((self.map_h, self.map_w), dtype=int)
            return

        self.face_id_map = np.zeros((self.map_h, self.map_w), dtype=int)
        image_infos = frame_info["image_infos"]
        eq_h = self.map_h
        eq_w = self.map_w

        # Precompute relative rotations from rig camera to each face camera.
        rig_R = np.asarray(frame_info["R"])
        face_params: list[tuple[np.ndarray, np.ndarray, int, int]] = []
        for img_id in image_ids:
            image_info = image_infos[img_id]
            K = np.asarray(image_info["K"])
            R_face = np.asarray(image_info["R"])
            R_rel = R_face @ rig_R.T
            face_params.append((R_rel, K, int(image_info["width"]), int(image_info["height"])))

        # Fill the face id map row by row to limit memory usage.
        self.face_id_map.fill(-1)
        u_coords = np.arange(eq_w, dtype=np.float32)

        for v in range(eq_h):
            v_coords = np.full(eq_w, v, dtype=np.float32)
            uvd = np.stack([u_coords, v_coords, np.ones(eq_w, dtype=np.float32)], axis=1)
            rays = colmap_interface.spherical_uvd_to_ray_in_cam(uvd, (eq_w, eq_h))

            row_face_ids = self.face_id_map[v]
            for face_id, (R_rel, K, width, height) in enumerate(face_params):
                if np.all(row_face_ids != -1):
                    break

                rays_face = rays @ R_rel.T
                z = rays_face[:, 2]
                in_front = z > 1e-6
                if not np.any(in_front):
                    continue

                rays_face = rays_face[in_front]
                z = z[in_front]
                uv = (K @ (rays_face.T / z)).T
                u_proj = uv[:, 0]
                v_proj = uv[:, 1]

                valid = (u_proj >= 0) & (u_proj < width) & (v_proj >= 0) & (v_proj < height)
                if not np.any(valid):
                    continue

                idx_in_front = np.where(in_front)[0][valid]
                assignable = row_face_ids[idx_in_front] == -1
                row_face_ids[idx_in_front[assignable]] = face_id

        # Fill any unassigned pixels with the first face id to avoid downstream index errors.
        unassigned = self.face_id_map == -1
        if np.any(unassigned):
            logger.warning(f"Face ID map has unassigned pixels; defaulting them to face 0 [{unassigned.sum()} pixels]")
            self.face_id_map[unassigned] = 0

        if self.conf.verbose:
            colors = {
                0: [255, 0, 0],
                1: [0, 255, 0],
                2: [0, 0, 255],
                3: [255, 255, 0],
                4: [255, 0, 255],
                5: [0, 255, 255],
            }
            color_map = np.zeros((eq_h, eq_w, 3), dtype=np.uint8)
            for face_id in range(len(frame_info["image_ids"])):
                color_map[self.face_id_map == face_id] = colors[face_id]
            cv2.imwrite(str(self.depthdata_folder / "face_id_map.png"), color_map)

    def has_frame(self, fid: int) -> bool:
        """Return True if we have depth data for this frame (on disk or in cache)."""
        return self._depthdata_cache.has_frame(fid)

    def get_depth_data(self, fid: int) -> DepthData | None:
        """Get DepthData for frame, loading from disk if not in cache. Evicts LRU when cache is full."""
        return self._depthdata_cache.get(fid)

    def known_frame_ids(self) -> list[int]:
        """Return list of frame ids that have depth data."""
        return self._depthdata_cache.known_frame_ids()

    def save_depthdata(self, fid: int) -> None:
        self._depthdata_cache.save_frame(fid)

    def load_depthdata(self, fid: int) -> DepthData | None:
        return self._depthdata_cache.get(fid)

    def validate_depthmap(self, fid: int) -> bool:
        if not self.has_frame(fid):
            return False

        check_validation_file = self.depthdata_folder / f"{fid}_validation_completed"
        if check_validation_file.exists():
            return True

        fid_data = self.get_depth_data(fid)
        if fid_data is None:
            return False
        try:
            frame_info = self.ci.get_frame_info(fid)
            dmap_fid = fid_data.dmap
            if dmap_fid is None:
                logger.info(f"Depth map missing for frame {fid}")
                return False

            mask_fid = (dmap_fid > self.conf.dmin) & (dmap_fid < self.conf.dmax)
            if mask_fid.sum() == 0:
                logger.info(f"No valid points for frame {fid}")
                fid_data.valid_mask = mask_fid
                return False

            if fid_data.segmentation_mask is not None:
                mask_fid &= fid_data.segmentation_mask > 0

            dmap_fid[~mask_fid] = 0

            merged_dmap = dmap_fid.copy()

            neighbor_frame_ids = fid_data.neighbor_frame_ids[: self.conf.n_neighbors]

            validity_counts = np.zeros_like(dmap_fid, dtype=int)

            for neighbor_fid in neighbor_frame_ids:
                if not self.has_frame(neighbor_fid):
                    continue
                neighbor_depth_data = self.get_depth_data(neighbor_fid)
                if neighbor_depth_data is None:
                    continue
                try:
                    neighbor_frame_info = self.ci.get_frame_info(neighbor_fid)
                    if neighbor_depth_data.dmap is None:
                        continue
                    neighbor_world_points = utils.depth_map_to_world_points(
                        neighbor_frame_info, neighbor_depth_data.dmap, self.conf.projection
                    )

                    # project the neighbor_world_points to the current frame and check the depth difference
                    h_dmap, w_dmap = dmap_fid.shape
                    uvd, valid_proj = depth_data.world_to_uvd(
                        self.conf.projection, neighbor_world_points.reshape(-1, 3), frame_info, w_dmap, h_dmap
                    )
                    if not np.any(valid_proj):
                        continue
                    uvd = uvd[valid_proj]
                    iu = uvd[:, 0].astype(int)
                    iv = uvd[:, 1].astype(int)
                    in_bounds = (iu >= 0) & (iu < w_dmap) & (iv >= 0) & (iv < h_dmap)
                    if not np.any(in_bounds):
                        continue
                    iu = iu[in_bounds]
                    iv = iv[in_bounds]
                    depth = uvd[in_bounds, 2].astype(float)
                    fid_depths = dmap_fid[iv, iu]
                    depth_diff_percentage = np.abs(fid_depths - depth) / (depth + 1e-6)
                    valid_depths = depth_diff_percentage < self.conf.depth_var_th

                    validity_layer = np.zeros_like(dmap_fid, dtype=bool)
                    validity_layer[iv[valid_depths], iu[valid_depths]] = True

                    merged_dmap[iv[valid_depths], iu[valid_depths]] += depth[valid_depths]
                    fid_data.valid_layers[neighbor_fid] = validity_layer
                    validity_counts[validity_layer] += 1
                finally:
                    self._depthdata_cache.unpin(neighbor_fid)

            validity_mask = validity_counts >= self.conf.n_validity_th
            dmap_fid[~validity_mask] = 0

            merged_dmap[validity_mask] /= validity_counts[validity_mask] + 1
            merged_dmap[~validity_mask] = 0

            fid_data.valid_mask = validity_mask
            fid_data.merged_dmap = merged_dmap

            fid_data.save(self.depthdata_folder)
            check_validation_file.touch()

            return True
        finally:
            self._depthdata_cache.unpin(fid)

    def get_frame_cloud(self, fid: int) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        try:
            fid_data = self.get_depth_data(fid)
            if fid_data is None:
                return None, None, None
            if fid_data.merged_dmap is None:
                return None, None, None

            frame_info = self.ci.get_frame_info(fid)

            validity = fid_data.valid_mask
            dmap = fid_data.dmap
            if validity is None or dmap is None or fid_data.img is None:
                return None, None, None
            dmap[~validity] = 0

            h, w = dmap.shape
            points = utils.depth_map_to_world_points(frame_info, dmap, self.conf.projection)
            img_input = fid_data.img
            colors = img_input[validity].reshape(-1, 3)
            points = points[validity].reshape(-1, 3)
            if fid_data.nmap is not None:
                normals = fid_data.nmap[validity].reshape(-1, 3)
            else:
                normals = None
            return points, colors, normals
        finally:
            self._depthdata_cache.unpin_thread()

    def _init_scene_data(self) -> tuple[dict[str, Any], dict[int, int]]:
        """
        Initialize scene_data with platforms, images, and empty vertices.

        Returns:
            tuple of (scene_data, colmap_to_mvs_image mapping)
        """
        # Build platform and image mappings from colmap reconstruction
        camera_to_platform: dict[int, int] = {}
        platforms: list[dict[str, Any]] = []

        colmap_to_mvs_camera: dict[int, int] = {}

        for rig_id in self.ci.recon.rigs:
            rig = self.ci.recon.rigs[rig_id]
            cameras: list[dict[str, Any]] = []
            poses: list[dict[str, Any]] = []
            platform: dict[str, Any] = {
                "name": f"platform_{rig_id}",
                "cameras": cameras,
                "poses": poses,
            }

            sensors_attr = "non_ref_sensors" if hasattr(rig, "non_ref_sensors") else "sensors"
            cam_ids = [rig.ref_sensor_id.id] + [s.id for s in getattr(rig, sensors_attr)]
            cam_ids = list(set(cam_ids))

            for cam_id in cam_ids:
                camera = self.ci.recon.cameras[cam_id]
                camera_entry = {
                    "cam_id": cam_id,
                    "name": f"camera_{cam_id}",
                    "model": camera.model,
                    "params": camera.params.tolist(),
                    "bandName": "",
                    "width": camera.width,
                    "height": camera.height,
                    "K": camera.calibration_matrix().tolist(),
                    "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "C": [0.0, 0.0, 0.0],
                }
                # do not set frame to frame R/C for platform cameras. MVS applies image pose and camera pose so it gets double applied if
                # they are non-identity.

                cameras.append(camera_entry)
                colmap_to_mvs_camera[cam_id] = len(cameras) - 1
                camera_to_platform[cam_id] = len(platforms)

            platforms.append(platform)

        # Build image list and mapping from colmap image_id to mvs image index
        colmap_to_mvs_image: dict[int, int] = {}
        images: list[dict[str, Any]] = []
        platform_pose_counts: dict[int, int] = {}

        for image_id, image in sorted(self.ci.recon.images.items()):
            camera_id = image.camera_id
            platform_idx = camera_to_platform[camera_id]

            # Extract pose (rotation and camera center)
            pose = image.cam_from_world()
            R = pose.rotation.matrix()
            t = pose.translation
            C = (-R.T @ t).tolist()
            R = R.tolist()

            # Add pose to platform
            pose_entry = {"R": R, "C": C}
            if platform_idx not in platform_pose_counts:
                platform_pose_counts[platform_idx] = 0
            pose_idx = platform_pose_counts[platform_idx]
            platforms[platform_idx]["poses"].append(pose_entry)
            platform_pose_counts[platform_idx] += 1

            mvs_image_idx = len(images)
            colmap_to_mvs_image[image_id] = mvs_image_idx

            image_entry = {
                "name": str(self.ci.get_image_folder() / image.name),
                "maskName": "",
                "platformID": platform_idx,
                "cameraID": colmap_to_mvs_camera[camera_id],
                "poseID": pose_idx,
                "ID": mvs_image_idx,
                "minDepth": 0.0,
                "avgDepth": 0.0,
                "maxDepth": 0.0,
                "viewScores": [],
            }
            images.append(image_entry)

        # Initialize scene_data with empty vertices
        scene_data = {
            "platforms": platforms,
            "images": images,
            "vertices": [],
            "verticesNormal": [],
            "verticesColor": [],
            "lines": [],
            "linesNormal": [],
            "linesColor": [],
            "transform": [],
            "obb": {},
        }

        return scene_data, colmap_to_mvs_image

    def _export_frame_to_scene(
        self,
        fid: int,
        colmap_to_mvs_image: dict[int, int],
        depth_th: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """
        Export a single frame's points as compact numpy arrays.

        Args:
            fid: frame id to export
            colmap_to_mvs_image: mapping from colmap image_id to mvs image index
            depth_th: depth threshold for exporting points (only points with depth < depth_th are exported)

        Returns:
            (positions, normals, colors_bgr, view_ids, view_counts) or None when
            no points are exported.
            - positions:   np.ndarray (N, 3)  float32
            - normals:     np.ndarray (N, 3)  float32
            - colors_bgr:  np.ndarray (N, 3)  uint8  (BGR order)
            - view_ids:    np.ndarray (V,)    uint32  – flat array of all image IDs
            - view_counts: np.ndarray (N,)    uint32  – number of views per vertex
        """
        try:
            fid_data = self.get_depth_data(fid)
            if fid_data is None:
                return None
            if (
                fid_data.merged_dmap is None
                or fid_data.valid_mask is None
                or fid_data.exported_mask is None
                or fid_data.img is None
            ):
                return None
            if self.face_id_map is None:
                raise ValueError("Face ID map is not initialized")

            frame_info = self.ci.get_frame_info(fid)

            dmap = fid_data.merged_dmap
            validity_mask = fid_data.valid_mask.copy()

            if depth_th is not None:
                validity_mask &= dmap < depth_th

            # filter out points that have already been exported
            validity_mask &= ~fid_data.exported_mask

            # generate a mask for step_size steps in the equirectangular image
            if self.conf.step_size > 1:
                step_size_mask = np.zeros_like(validity_mask, dtype=bool)
                step_size_mask[:: self.conf.step_size, :: self.conf.step_size] = True
                validity_mask &= step_size_mask

            _h, w = dmap.shape
            points = utils.depth_map_to_world_points(frame_info, dmap, self.conf.projection)
            img_input = fid_data.img

            pixel_indices = np.argwhere(validity_mask)
            if len(pixel_indices) == 0:
                return None

            idx_array = pixel_indices[:, 0] * w + pixel_indices[:, 1]
            colors_rgb = img_input[validity_mask].reshape(-1, 3)
            points_valid = points[validity_mask].reshape(-1, 3).astype(np.float32)

            nmap = fid_data.nmap
            if nmap is None:
                raise ValueError(f"Normals are not estimated for frame {fid}")
            nmap_valid = nmap[validity_mask].reshape(-1, 3).astype(np.float32)

            # Build visibility for each point: start with empty lists
            n_points = len(idx_array)
            point_visibility: list[list[int]] = [[] for _ in range(n_points)]

            # Map from idx to position in our arrays
            idx_to_pos = {idx: pos for pos, idx in enumerate(idx_array)}

            # Extract visibility mask for each neighbor frame
            for nid, vlayer in fid_data.valid_layers.items():
                if not self.has_frame(nid):
                    continue
                vlayer = validity_mask & vlayer

                vis_pixel_indices = np.argwhere(vlayer)
                if len(vis_pixel_indices) == 0:
                    continue

                vis_indices = vis_pixel_indices[:, 0] * w + vis_pixel_indices[:, 1]
                face_ids = self.face_id_map[vis_pixel_indices[:, 0], vis_pixel_indices[:, 1]]

                nid_info = self.ci.get_frame_info(nid)

                for idx, face_id in zip(vis_indices, face_ids):
                    if idx in idx_to_pos:
                        nid_image_id = nid_info["image_ids"][face_id]
                        if nid_image_id in colmap_to_mvs_image:
                            mvs_img_id = colmap_to_mvs_image[nid_image_id]
                            point_visibility[idx_to_pos[idx]].append(mvs_img_id)

                points_vis = points[vlayer]
                # project the visible points to the neighbor frame & mark them as exported
                neighbor_depth_data = self.get_depth_data(nid)
                if neighbor_depth_data is not None and neighbor_depth_data.exported_mask is not None:
                    mask_h, mask_w = neighbor_depth_data.exported_mask.shape
                    uvd, valid_proj = depth_data.world_to_uvd(
                        self.conf.projection, points_vis.reshape(-1, 3), self.ci.get_frame_info(nid), mask_w, mask_h
                    )
                    iu = np.where(valid_proj, uvd[:, 0], -1).astype(int)
                    iv = np.where(valid_proj, uvd[:, 1], -1).astype(int)
                    valid = valid_proj & (iu >= 0) & (iu < mask_w) & (iv >= 0) & (iv < mask_h)
                    if np.any(valid):
                        neighbor_depth_data.exported_mask[iv[valid], iu[valid]] = True

            # Convert RGB → BGR
            colors_bgr = colors_rgb[:, ::-1].copy().astype(np.uint8)

            # Pack per-vertex views into flat arrays (CSR-style) to avoid Python dicts
            all_ids: list[int] = []
            counts = np.empty(n_points, dtype=np.uint32)
            for i in range(n_points):
                seen = set(point_visibility[i])
                all_ids.extend(seen)
                counts[i] = len(seen)
            view_ids = np.array(all_ids, dtype=np.uint32) if all_ids else np.empty(0, dtype=np.uint32)

            return points_valid, nmap_valid, colors_bgr, view_ids, counts
        finally:
            self._depthdata_cache.unpin_thread()

    def export_scene_data(self) -> dict[str, Any]:
        """
        Export all depth data to scene_data format using compact numpy arrays.

        Vertex positions, normals, and colors are stored as numpy arrays instead
        of per-vertex Python dicts, cutting memory use by ~10-20x for large scenes.

        Returns:
            dict: scene_data dictionary compatible with SceneInterface.save()
        """

        self._depthdata_cache.clear_cache()
        # reset the max frames to 10 to avoid memory issues as scene_data is large
        self._depthdata_cache.reset_max_frames(10)

        # Initialize scene_data with platforms and images
        scene_data, colmap_to_mvs_image = self._init_scene_data()

        # Accumulate as numpy array batches (one per frame) to avoid per-vertex dicts.
        # Views are stored CSR-style: flat view_ids array + per-vertex counts → offsets.
        xyz_batches: list[np.ndarray] = []
        normal_batches: list[np.ndarray] = []
        color_batches: list[np.ndarray] = []
        view_id_batches: list[np.ndarray] = []
        view_count_batches: list[np.ndarray] = []

        total_points = 0
        frame_ids = self.known_frame_ids()
        with ProgressLogger(
            len(frame_ids), every_n=max(1, len(frame_ids) // 10), desc="Exporting to scene data", logger=logger
        ) as progress:
            for fid in frame_ids:
                result = self._export_frame_to_scene(fid, colmap_to_mvs_image, depth_th=None)
                if result is not None:
                    pts, nrm, col, vids, vcnts = result
                    xyz_batches.append(pts)
                    normal_batches.append(nrm)
                    color_batches.append(col)
                    view_id_batches.append(vids)
                    view_count_batches.append(vcnts)
                    total_points += len(pts)
                progress.update()

        # Store compact arrays in scene_data (SceneInterface.save understands both formats)
        if xyz_batches:
            scene_data["vertices_xyz"] = np.concatenate(xyz_batches, axis=0)
            scene_data["normals_array"] = np.concatenate(normal_batches, axis=0)
            scene_data["colors_array"] = np.concatenate(color_batches, axis=0)
            all_view_ids = np.concatenate(view_id_batches)
            all_view_counts = np.concatenate(view_count_batches)
        else:
            scene_data["vertices_xyz"] = np.empty((0, 3), dtype=np.float32)
            scene_data["normals_array"] = np.empty((0, 3), dtype=np.float32)
            scene_data["colors_array"] = np.empty((0, 3), dtype=np.uint8)
            all_view_ids = np.empty(0, dtype=np.uint32)
            all_view_counts = np.empty(0, dtype=np.uint32)

        # CSR offsets: offsets[i] is the start index in view_ids for vertex i
        offsets = np.empty(len(all_view_counts) + 1, dtype=np.uint64)
        offsets[0] = 0
        np.cumsum(all_view_counts, dtype=np.uint64, out=offsets[1:])
        scene_data["views_image_ids"] = all_view_ids
        scene_data["views_offsets"] = offsets

        logger.info(f"Exported {total_points} points to scene data")
        return scene_data

    def run(self, ci: colmap_interface.ColmapInterface) -> None:
        def _validate_with_unpin(fid: int) -> None:
            try:
                self.validate_depthmap(fid)
            finally:
                self._depthdata_cache.unpin_thread()

        parallel_executor = ParallelExecutor(max_workers=self.conf.max_workers)
        parallel_executor.run_in_parallel_no_return(
            _validate_with_unpin, item_list=ci.frame_ids(), progress_desc="Validating depthmaps"
        )
        self._depthdata_cache.print_cache_state()

    def estimate_frame_normals(self) -> None:
        """
        Estimate normals for each frame.
        """

        def _estimate_normals(fid: int) -> None:
            try:
                fid_data = self.get_depth_data(fid)
                if fid_data is None:
                    return
                frame_info = self.ci.get_frame_info(fid)
                dmap = fid_data.dmap
                if dmap is None:
                    return
                nmap = utils.estimate_normal_map_gradient(frame_info, dmap, self.conf.projection)
                fid_data.nmap = nmap
            finally:
                self._depthdata_cache.unpin_thread()

        parallel_executor = ParallelExecutor(max_workers=self.conf.max_workers)
        parallel_executor.run_in_parallel_no_return(
            _estimate_normals, item_list=self.known_frame_ids(), progress_desc="Estimating normals"
        )

    def run_plane_clustering(self) -> None:
        def _run_plane_clustering_for_frame(fid: int, pc_conf: PlaneClusterConfig) -> None:
            try:
                check_file = self.depthdata_folder / f"{fid}_plane_completed"
                fid_data = self.get_depth_data(fid)
                if fid_data is None:
                    return
                if check_file.exists():
                    if fid_data.planes is not None and fid_data.plane_id_map is not None:
                        self._register_planes_from_dd(fid_data)
                    return
                if fid_data.nmap is None or fid_data.dmap is None:
                    return
                if fid_data.plane_id_map is not None:  # already clustered
                    self._register_planes_from_dd(fid_data)
                    return
                frame_info = self.ci.get_frame_info(fid)
                pc = PlaneClustering(self.ci, pc_conf)
                fid_data.plane_id_map, fid_data.planes, fid_data.plane_sfm_point_ids = pc.run_clustering(
                    frame_info, fid_data.dmap, fid_data.nmap
                )
                fid_data.save(self.depthdata_folder)
                self._register_planes_from_dd(fid_data)
                if self.conf.verbose:
                    pc.save_colorized_cloud()
                    pc.save_sfm_planes_cloud()
                    pc.save_statistics()
                    pc.save_overlay_image()
                    pc.save_updated_maps_and_cloud()
                check_file.touch()
            finally:
                self._depthdata_cache.unpin_thread()

        pc_conf = self.conf.plane_clustering.model_copy(
            update={
                "dataset": self.conf.dataset,
                "dmap_folder": self.conf.dmap_folder,
                "metric_scale": self.conf.metric_scale,
                "dmin": self.conf.dmin,
                "dmax": self.conf.dmax,
                "out_dir": self.conf.out_folder / "plane_eval",
                "projection": self.conf.projection,
                "verbose": self.conf.verbose,
                "save_overlay_image": False,
                "save_updated_maps": False,
            }
        )

        self._depthdata_cache.print_cache_state()

        with self._plane_registry_lock:
            self._plane_registry = []

        time_start = time.time()
        parallel_executor = ParallelExecutor(max_workers=6)
        parallel_executor.run_in_parallel_no_return(
            _run_plane_clustering_for_frame,
            item_list=self.known_frame_ids(),
            progress_desc="Running plane clustering",
            pc_conf=pc_conf,
        )
        time_end = time.time()
        elapsed = time_end - time_start
        n_frames = len(self.known_frame_ids())
        logger.info(
            "Time taken for plane clustering: %.2f seconds (%.2f s per frame)",
            elapsed,
            elapsed / n_frames if n_frames else 0,
        )

        self._depthdata_cache.print_cache_state()

        logger.info(
            "Plane registry built: %d plane entries across %d frames",
            len(self._plane_registry),
            len({e.fid for e in self._plane_registry}),
        )

    def _register_planes_from_dd(self, dd: "DepthData") -> None:
        """Append per-plane registry entries for one DepthData. Thread-safe.

        Stored ``PlaneEntry.plane`` always has a unit-length normal (and ``d``
        rescaled accordingly so the plane equation is preserved). Planes whose
        normals are degenerate (``||n|| < 1e-12``) are dropped here, so downstream
        code can assume every entry has a valid unit normal.
        """
        if dd.planes is None or dd.plane_id_map is None:
            return
        sfm_ids = dd.plane_sfm_point_ids or {}
        entries: list[PlaneEntry] = []
        for pid, plane in enumerate(dd.planes):
            n_pixels = int(np.count_nonzero(dd.plane_id_map == pid))
            if n_pixels == 0:
                continue
            ids = sfm_ids.get(pid)
            if ids is None or len(ids) == 0:
                continue
            plane_arr = np.asarray(plane, dtype=np.float64).copy()
            normal_norm = float(np.linalg.norm(plane_arr[:3]))
            if normal_norm < 1e-12:
                logger.debug(
                    "Frame %d plane %d: degenerate normal (||n||=%.3e); dropping from registry",
                    int(dd.fid),
                    int(pid),
                    normal_norm,
                )
                continue
            plane_arr /= normal_norm  # unit normal; d rescaled by the same factor
            entries.append(
                PlaneEntry(
                    fid=int(dd.fid),
                    pid=int(pid),
                    plane=plane_arr,
                    sfm_point_ids=np.asarray(ids, dtype=np.int64).copy(),
                    n_pixels=n_pixels,
                )
            )
        if not entries:
            return
        with self._plane_registry_lock:
            self._plane_registry.extend(entries)

    def update_plane_sfm_points(self) -> None:
        """For every PlaneEntry in ``_plane_registry``, append nearby visible SfM point ids.

        For each frame's planes, gather SfM points that are in the frame's FoV
        (``ColmapInterface.get_frame_fov_point_ids`` already enforces positive depth,
        in-bounds projection, and estimated-normal-faces-camera) and assign each one
        to the first plane (in registry order) whose plane equation is satisfied
        within ``conf.sfm_plane_assignment_dist_th``. Points already in some plane's
        ``sfm_point_ids`` for the same frame are skipped.

        Frames are processed in parallel: each frame writes only to its own
        ``PlaneEntry`` objects (unique ``(fid, pid)`` keys), so there is no shared
        mutable state across workers. ``ColmapInterface.get_frame_fov_point_ids`` is
        pure compute; ``get_frame_info`` / ``get_points3d_xyz`` are read-only or
        lock-protected — all safe to call concurrently.

        Mutates ``entry.sfm_point_ids`` in place.
        """
        if not self._plane_registry:
            return

        # Group registry entries by frame id (preserve registry order).
        entries_by_fid: dict[int, list[int]] = {}
        for i, e in enumerate(self._plane_registry):
            entries_by_fid.setdefault(e.fid, []).append(i)

        dist_th = float(self.conf.sfm_plane_assignment_dist_th)

        def _process_one_frame(fid: int) -> None:
            try:
                entry_indices = entries_by_fid[fid]
                fov_point_ids = self.ci.get_frame_fov_point_ids(fid)
                if fov_point_ids.size == 0:
                    return
                # Need the frame's plane_id_map to verify each candidate's projected pixel
                # is actually labelled with the plane it's being assigned to.
                dd = self.get_depth_data(fid)
                if dd is None or dd.plane_id_map is None:
                    return
                plane_id_map = dd.plane_id_map
                map_h, map_w = int(plane_id_map.shape[0]), int(plane_id_map.shape[1])

                # Drop points already claimed by some plane in this frame.
                already: set[int] = set()
                for entry_idx in entry_indices:
                    already.update(self._plane_registry[entry_idx].sfm_point_ids.tolist())
                if already:
                    already_arr = np.fromiter(already, dtype=np.int64, count=len(already))
                    keep = ~np.isin(fov_point_ids, already_arr)
                    candidate_ids = fov_point_ids[keep]
                else:
                    candidate_ids = fov_point_ids
                if candidate_ids.size == 0:
                    return

                xyz = self.ci.get_points3d_xyz(candidate_ids)

                # Project candidates once and look up the plane label at each pixel.
                frame_info = self.ci.get_frame_info(fid)
                uvd, valid_proj = depth_data.world_to_uvd(self.conf.projection, xyz, frame_info, map_w, map_h)
                in_bounds = (
                    valid_proj & (uvd[:, 0] >= 0.0) & (uvd[:, 0] < map_w) & (uvd[:, 1] >= 0.0) & (uvd[:, 1] < map_h)
                )
                if not np.any(in_bounds):
                    return
                candidate_ids = candidate_ids[in_bounds]
                xyz = xyz[in_bounds]
                u_int = np.clip(np.round(uvd[in_bounds, 0]).astype(np.intp), 0, map_w - 1)
                v_int = np.clip(np.round(uvd[in_bounds, 1]).astype(np.intp), 0, map_h - 1)
                labels_at_uv = plane_id_map[v_int, u_int]

                for entry_idx in entry_indices:
                    if candidate_ids.size == 0:
                        break
                    entry = self._plane_registry[entry_idx]
                    n = entry.plane[:3]  # unit normal (registry invariant)
                    d = float(entry.plane[3])
                    signed = xyz @ n + d
                    close = (np.abs(signed) < dist_th) & (labels_at_uv == int(entry.pid))
                    if not np.any(close):
                        continue
                    new_ids = candidate_ids[close].astype(np.int64)
                    entry.sfm_point_ids = np.unique(np.concatenate([entry.sfm_point_ids, new_ids]))
                    # Remove just-claimed ids so subsequent planes can't double-claim.
                    remain = ~close
                    candidate_ids = candidate_ids[remain]
                    xyz = xyz[remain]
                    labels_at_uv = labels_at_uv[remain]
            finally:
                self._depthdata_cache.unpin_thread()

        parallel_executor = ParallelExecutor(max_workers=self.conf.max_workers)
        parallel_executor.run_in_parallel_no_return(
            _process_one_frame,
            item_list=list(entries_by_fid.keys()),
            progress_desc="Augmenting plane SFM assignments",
        )

    def _build_plane_merge_groups(self, entries: list[PlaneEntry], stage_times: dict[str, float]) -> list[list[int]]:
        """Build cross-frame plane groups via co-occurrence + seed-anchored BFS.

        Returns groups (each a list of indices into ``entries``) of size >= 2.
        Updates ``stage_times`` with per-stage seconds.
        """
        n = len(entries)
        cos_thresh = float(np.cos(np.deg2rad(20)))
        min_shared = int(self.conf.plane_merge_min_shared_points)
        max_group_frames = int(self.conf.plane_merge_max_group_frames)

        # Stack pre-normalised normals from the registry (unit length, guaranteed at registration time).
        t0 = time.perf_counter()
        normals = (
            np.stack([e.plane[:3] for e in entries], axis=0).astype(np.float64, copy=False)
            if n > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
        stage_times["groups.normals"] = stage_times.get("groups.normals", 0.0) + time.perf_counter() - t0

        # Inverted index sfm_point_id -> sorted list of plane indices that see this SfM point.
        # ``planes_by_sfm_point[sid]`` is sorted ascending because we append in order of ``plane_idx``.
        t0 = time.perf_counter()
        planes_by_sfm_point: dict[int, list[int]] = {}
        for plane_idx, entry in enumerate(entries):
            for sid in entry.sfm_point_ids.tolist():
                planes_by_sfm_point.setdefault(int(sid), []).append(plane_idx)
        stage_times["groups.inv_index"] = stage_times.get("groups.inv_index", 0.0) + time.perf_counter() - t0

        # Co-occurrence count over plane pairs that share at least one SfM point and live in
        # different frames. ``itertools.combinations`` emits sorted pairs since the input is sorted,
        # so the (a, b) tuples are already canonical (a < b).
        t0 = time.perf_counter()
        pair_shared_counts: Counter[tuple[int, int]] = Counter()
        for sharing_planes in planes_by_sfm_point.values():
            for plane_a, plane_b in itertools.combinations(sharing_planes, 2):
                if entries[plane_a].fid != entries[plane_b].fid:
                    pair_shared_counts[(plane_a, plane_b)] += 1
        stage_times["groups.pair_counts"] = stage_times.get("groups.pair_counts", 0.0) + time.perf_counter() - t0

        t0 = time.perf_counter()
        edges_by_node: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
        n_candidate_pairs = 0
        for (plane_a, plane_b), shared_count in pair_shared_counts.items():
            if shared_count < min_shared:
                continue
            if abs(float(np.dot(normals[plane_a], normals[plane_b]))) < cos_thresh:
                continue
            edges_by_node[plane_a].append((plane_b, shared_count))
            edges_by_node[plane_b].append((plane_a, shared_count))
            n_candidate_pairs += 1
        for adj in edges_by_node.values():
            adj.sort(key=lambda kv: -kv[1])
        stage_times["groups.edges"] = stage_times.get("groups.edges", 0.0) + time.perf_counter() - t0

        logger.info(
            "Plane merge: %d candidate edges from %d co-occurring pairs",
            n_candidate_pairs,
            len(pair_shared_counts),
        )

        # Seed-anchored BFS with seed-normal drift guard and frame cap.
        t0 = time.perf_counter()
        seed_order = sorted(range(n), key=lambda i: -entries[i].n_pixels)
        assigned = [False] * n
        groups: list[list[int]] = []
        for seed in seed_order:
            if assigned[seed]:
                continue
            n_seed = normals[seed]
            group = [seed]
            group_fids: set[int] = {entries[seed].fid}
            assigned[seed] = True
            frontier: list[int] = [seed]
            while frontier:
                cur = frontier.pop(0)
                for nb, _shared in edges_by_node[cur]:
                    if assigned[nb]:
                        continue
                    if abs(float(np.dot(n_seed, normals[nb]))) < cos_thresh:
                        continue
                    fid_nb = entries[nb].fid
                    if fid_nb not in group_fids and len(group_fids) >= max_group_frames:
                        continue
                    assigned[nb] = True
                    group.append(nb)
                    group_fids.add(fid_nb)
                    frontier.append(nb)
            if len(group) >= 2:
                groups.append(group)
        stage_times["groups.bfs"] = stage_times.get("groups.bfs", 0.0) + time.perf_counter() - t0
        return groups

    def _refine_group_plane(
        self,
        group: list[int],
        entries: list[PlaneEntry],
        normals: np.ndarray,
        ransac_dist_th: float,
        ransac_cos_th: float,
        sfm_dist_th: float,
        sfm_min_points: int,
        stage_times: dict[str, float],
    ) -> tuple[np.ndarray | None, list[tuple[int, int, np.ndarray]]]:
        """Fit a refined plane for one group; returns (plane, member_meta).

        ``member_meta`` is a list of ``(fid, pid, mask)`` for frames whose data was
        successfully gathered. The caller is responsible for unpinning DepthData.
        Updates ``stage_times`` with per-stage seconds.
        """
        seed_idx = group[0]
        n_seed = normals[seed_idx]
        ref_normal = np.zeros(3, dtype=np.float64)
        for gi in group:
            n_gi = normals[gi]
            sign = 1.0 if float(np.dot(n_gi, n_seed)) >= 0.0 else -1.0
            ref_normal += sign * n_gi * float(entries[gi].n_pixels)
        rn = float(np.linalg.norm(ref_normal))
        ref_normal = (ref_normal / rn) if rn > 1e-12 else n_seed.copy()

        t0 = time.perf_counter()
        all_pts: list[np.ndarray] = []
        all_nrm: list[np.ndarray] = []
        member_meta: list[tuple[int, int, np.ndarray]] = []
        for gi in group:
            e = entries[gi]
            dd = self.get_depth_data(e.fid)
            if dd is None or dd.dmap is None or dd.nmap is None or dd.plane_id_map is None:
                continue
            mask = dd.plane_id_map == e.pid
            flat_idx = np.flatnonzero(mask.ravel())
            if flat_idx.size == 0:
                continue
            frame_info = self.ci.get_frame_info(e.fid)
            pts = utils.depth_map_indices_to_world_points(frame_info, dd.dmap, self.conf.projection, flat_idx)
            nrm = dd.nmap.reshape(-1, 3)[flat_idx].astype(np.float64)
            all_pts.append(pts)
            all_nrm.append(nrm)
            member_meta.append((e.fid, e.pid, mask))
        stage_times["fit.collect"] = stage_times.get("fit.collect", 0.0) + time.perf_counter() - t0
        if not all_pts:
            return None, []

        t0 = time.perf_counter()
        cat_pts = np.concatenate(all_pts, axis=0).astype(np.float32, copy=False)
        cat_nrm = np.concatenate(all_nrm, axis=0).astype(np.float32, copy=False)
        indices = np.arange(cat_pts.shape[0], dtype=np.intp)
        ransac_pl, _inliers = ransac_plane(
            cat_pts,
            cat_nrm,
            indices,
            iterations=int(self.conf.plane_clustering.ransac_iterations),
            dist_th=ransac_dist_th,
            cos_th=ransac_cos_th,
            cam_center=None,
        )
        stage_times["fit.ransac"] = stage_times.get("fit.ransac", 0.0) + time.perf_counter() - t0
        if ransac_pl is None:
            return None, member_meta

        if float(np.dot(ransac_pl[:3], ref_normal)) < 0.0:
            ransac_pl = ransac_pl.copy()
            ransac_pl[:3] *= -1.0
            ransac_pl[3] *= -1.0

        t0 = time.perf_counter()
        sfm_ids_union = np.unique(np.concatenate([entries[gi].sfm_point_ids for gi in group]))
        sfm_xyz = self.ci.get_points3d_xyz(sfm_ids_union)
        anchored = PlaneClustering.refine_plane_by_sfm(
            ransac_pl, sfm_xyz, min_points=sfm_min_points, dist_th=sfm_dist_th
        )
        stage_times["fit.sfm_anchor"] = stage_times.get("fit.sfm_anchor", 0.0) + time.perf_counter() - t0
        final_plane = np.asarray(anchored if anchored is not None else ransac_pl, dtype=np.float64)
        return final_plane, member_meta

    def _snap_frame_plane_to_dmap(
        self,
        fid: int,
        pid: int,
        mask: np.ndarray,
        plane: np.ndarray,
        stage_times: dict[str, float],
    ) -> tuple[int, int]:
        """Update one frame's dmap/nmap/planes[pid] using the refined plane.

        Returns (n_updated_pixels, n_skipped_pixels) for telemetry.
        Updates ``stage_times`` with per-stage seconds.
        """
        t0 = time.perf_counter()
        dd = self.get_depth_data(fid)
        if dd is None or dd.dmap is None or dd.plane_id_map is None or dd.planes is None:
            stage_times["pushback.compute"] = stage_times.get("pushback.compute", 0.0) + time.perf_counter() - t0
            return 0, 0
        frame_info = self.ci.get_frame_info(fid)
        R, t, _c = depth_data.frame_pose(self.conf.projection, frame_info)
        n_w = np.asarray(plane[:3], dtype=np.float64)
        d_w = float(plane[3])
        n_c = R @ n_w
        d_c = d_w - float(n_c @ t)

        h, w = dd.dmap.shape
        vv, uu = np.where(mask)
        if uu.size == 0:
            stage_times["pushback.compute"] = stage_times.get("pushback.compute", 0.0) + time.perf_counter() - t0
            return 0, 0
        flat_idx = vv.astype(np.intp) * w + uu.astype(np.intp)
        dirs = depth_data.dmap_pixel_rays(self.conf.projection, frame_info, w, h, flat_idx=flat_idx)
        denom = dirs @ n_c
        eps = 1e-8
        safe_denom = np.where(np.abs(denom) > eps, denom, 1.0)
        lam = -d_c / safe_denom
        ok = (np.abs(denom) > eps) & (lam > 0.0)

        vv_ok = vv[ok]
        uu_ok = uu[ok]
        lam_ok = lam[ok]
        dirs_ok = dirs[ok]

        # Compare cam-frame point locations (original vs snapped) along each ray.
        # Pixels whose snapped position moved more than ``plane_refinement_max_point_move_m``
        # are rejected: keep the original depth/normal and clear the plane label so the pixel
        # no longer claims to belong to this plane.
        orig_depths = dd.dmap[vv_ok, uu_ok].astype(np.float64, copy=False)
        cam_orig = dirs_ok * orig_depths[:, None]
        cam_new = dirs_ok * lam_ok[:, None]
        move = np.linalg.norm(cam_new - cam_orig, axis=1)
        max_move = float(self.conf.plane_refinement_max_point_move_m)
        accept = move <= max_move
        reject = ~accept

        if np.any(accept):
            vv_acc = vv_ok[accept]
            uu_acc = uu_ok[accept]
            dd.dmap[vv_acc, uu_acc] = lam_ok[accept].astype(dd.dmap.dtype, copy=False)
            if dd.nmap is not None:
                dd.nmap[vv_acc, uu_acc] = n_w.astype(dd.nmap.dtype, copy=False)
        if np.any(reject):
            dd.plane_id_map[vv_ok[reject], uu_ok[reject]] = -1

        dd.planes[pid] = plane.astype(dd.planes[pid].dtype, copy=False)
        stage_times["pushback.compute"] = stage_times.get("pushback.compute", 0.0) + time.perf_counter() - t0

        t0 = time.perf_counter()
        dd.save(self.depthdata_folder)
        stage_times["pushback.io"] = stage_times.get("pushback.io", 0.0) + time.perf_counter() - t0

        n_updated = int(np.count_nonzero(accept))
        n_skipped = int(uu.size) - n_updated
        return n_updated, n_skipped

    def merge_planes_across_frames_via_sfm(self) -> None:
        """Merge similar planes across frames; refit and snap dmap/nmap on plane pixels."""
        if not self.conf.plane_merge_enabled:
            logger.info("Plane merge disabled (plane_merge_enabled=False)")
            return

        with self._plane_registry_lock:
            entries = list(self._plane_registry)
        if not entries:
            logger.info("Plane merge: empty registry, nothing to do")
            return

        self.update_plane_sfm_points()

        logger.info(
            "Plane merge: %d entries over %d frames",
            len(entries),
            len({e.fid for e in entries}),
        )

        merge_t0 = time.perf_counter()
        stage_times: dict[str, float] = {}

        ransac_dist_th = 0.1
        ransac_cos_th = float(np.cos(np.deg2rad(25)))
        sfm_dist_th = float(0.1)
        sfm_min_points = int(self.conf.plane_merge_sfm_min_points)

        # Build groups (uses cached normals derived from entries).
        groups = self._build_plane_merge_groups(entries, stage_times)
        if not groups:
            logger.info("Plane merge: no merge groups formed")
            self._log_merge_stage_times(stage_times, time.perf_counter() - merge_t0)
            return
        sizes = [len(g) for g in groups]
        logger.info(
            "Plane merge: %d groups (planes per group: min=%d mean=%.1f max=%d)",
            len(groups),
            min(sizes),
            float(np.mean(sizes)),
            max(sizes),
        )

        # Per-plane color palette: grouped planes get bright saturated colors that are shared
        # across all frames in the same merge group; singleton planes (no group) get unique
        # darker colors so they're distinguishable from each other and from grouped planes.
        # Fixed seeds keep the palettes reproducible across runs.
        group_keys: list[list[tuple[int, int]]] = [
            [(entries[entry_idx].fid, entries[entry_idx].pid) for entry_idx in group] for group in groups
        ]
        grouped_keys_set: set[tuple[int, int]] = {key for keys in group_keys for key in keys}
        singleton_keys: list[tuple[int, int]] = [
            (e.fid, e.pid) for e in entries if (e.fid, e.pid) not in grouped_keys_set
        ]
        group_colors = _build_hsv_palette(n=len(group_keys), seed=0, sat_range=(0.7, 1.0), val_range=(0.85, 1.0))
        singleton_colors = _build_hsv_palette(
            n=len(singleton_keys), seed=1, sat_range=(0.6, 1.0), val_range=(0.25, 0.45)
        )
        plane_to_color: dict[tuple[int, int], np.ndarray] = {}
        for gid, keys in enumerate(group_keys):
            for key in keys:
                plane_to_color[key] = group_colors[gid]
        for sid, key in enumerate(singleton_keys):
            plane_to_color[key] = singleton_colors[sid]

        # Stack pre-normalised normals from the registry (unit length, guaranteed at registration time).
        t0 = time.perf_counter()
        normals = np.stack([e.plane[:3] for e in entries], axis=0).astype(np.float64, copy=False)
        stage_times["fit.precompute_normals"] = time.perf_counter() - t0

        n_planes_refined = 0
        n_frames_touched: set[int] = set()
        n_skipped_pixels = 0
        n_updated_pixels = 0
        n_groups_failed = 0

        for g_idx, group in enumerate(groups):
            try:
                final_plane, member_meta = self._refine_group_plane(
                    group,
                    entries,
                    normals,
                    ransac_dist_th=ransac_dist_th,
                    ransac_cos_th=ransac_cos_th,
                    sfm_dist_th=sfm_dist_th,
                    sfm_min_points=sfm_min_points,
                    stage_times=stage_times,
                )
                if final_plane is None:
                    n_groups_failed += 1
                    logger.warning("Plane merge group %d: RANSAC failed; skipping", g_idx)
                    continue
                for fid, pid, mask in member_meta:
                    n_ok, n_skip = self._snap_frame_plane_to_dmap(fid, pid, mask, final_plane, stage_times)
                    if n_ok > 0:
                        n_planes_refined += 1
                        n_frames_touched.add(fid)
                    n_skipped_pixels += n_skip
                    n_updated_pixels += n_ok
            finally:
                self._depthdata_cache.unpin_thread()

        if self.conf.save_refined_clouds and n_frames_touched:
            t0 = time.perf_counter()
            self.conf.out_pts.mkdir(parents=True, exist_ok=True)
            n_clouds_saved = 0
            try:
                for fid in sorted(n_frames_touched):
                    if self._save_merged_cloud_for_frame(fid, plane_to_color):
                        n_clouds_saved += 1
            finally:
                self._depthdata_cache.unpin_thread()
            stage_times["save_clouds"] = time.perf_counter() - t0
            logger.info(
                "Plane merge: saved %d refined point clouds to %s",
                n_clouds_saved,
                self.conf.out_pts,
            )

        if self.conf.save_refined_clouds:
            t0 = time.perf_counter()
            self.conf.out_pts.mkdir(parents=True, exist_ok=True)
            entries_by_fid: dict[int, list[PlaneEntry]] = {}
            for entry in entries:
                entries_by_fid.setdefault(int(entry.fid), []).append(entry)
            n_sfm_clouds_saved = 0
            for fid in sorted(entries_by_fid):
                if self._save_sfm_planes_cloud_for_frame(fid, entries_by_fid[fid], plane_to_color):
                    n_sfm_clouds_saved += 1
            stage_times["save_sfm_clouds"] = time.perf_counter() - t0
            logger.info(
                "Plane merge: saved %d SFM-plane point clouds to %s",
                n_sfm_clouds_saved,
                self.conf.out_pts,
            )

        total_elapsed = time.perf_counter() - merge_t0
        logger.info(
            "Plane merge: refined %d planes across %d frames (groups=%d failed=%d updated_px=%d skipped_px=%d)",
            n_planes_refined,
            len(n_frames_touched),
            len(groups),
            n_groups_failed,
            n_updated_pixels,
            n_skipped_pixels,
        )
        self._log_merge_stage_times(stage_times, total_elapsed)

    def _save_merged_cloud_for_frame(
        self,
        fid: int,
        plane_to_color: dict[tuple[int, int], np.ndarray],
    ) -> bool:
        """Save a colorized cloud for a frame whose dmap was updated by the merge.

        Only pixels labelled with a plane that has an entry in ``plane_to_color`` are
        saved. Their color is the registered one (groups → bright; singletons → unique
        darker). Pixels labelled with planes that never reached the registry (no SfM
        support, degenerate normal, etc.) are dropped, as are unlabelled pixels.

        Returns True on success. File path: ``out_pts / "{keyframe_name}-merged.ply"``.
        """
        dd = self.get_depth_data(fid)
        if dd is None or dd.dmap is None or dd.plane_id_map is None:
            return False
        valid = dd.dmap > 0
        if True:
            valid = valid & (dd.plane_id_map >= 0)
        if not np.any(valid):
            return False

        # Build a per-frame pid -> RGB LUT and drop pixels whose plane isn't registered in
        # plane_to_color (typically planes that had no SfM observations and were skipped at
        # registration time, so they have no group/singleton color assigned).
        n_planes = len(dd.planes) if dd.planes is not None else 0
        pid_to_color = np.zeros((max(1, n_planes), 3), dtype=np.uint8)
        pid_in_palette = np.zeros(max(1, n_planes), dtype=bool)
        for pid in range(n_planes):
            color = plane_to_color.get((int(fid), pid))
            if color is not None:
                pid_to_color[pid] = color
                pid_in_palette[pid] = True
        if n_planes > 0:
            safe_labels = np.where(valid, dd.plane_id_map, 0).astype(np.intp)
            valid = valid & pid_in_palette[safe_labels]
        if not np.any(valid):
            return False

        frame_info = self.ci.get_frame_info(fid)
        points = utils.depth_map_to_world_points(frame_info, dd.dmap, self.conf.projection)[valid]
        colors = pid_to_color[dd.plane_id_map[valid]]
        normals = dd.nmap[valid].reshape(-1, 3) if dd.nmap is not None else None
        out_path = self.conf.out_pts / f"{dd.image_name()}-merged.ply"
        utils.save_point_cloud(points.reshape(-1, 3), colors, normals, out_path)
        return True

    def _save_sfm_planes_cloud_for_frame(
        self,
        fid: int,
        frame_entries: list[PlaneEntry],
        plane_to_color: dict[tuple[int, int], np.ndarray],
    ) -> bool:
        """Save the SFM 3D points assigned to planes in this frame.

        Reads each plane's SfM ids straight from ``frame_entries`` (the
        ``_plane_registry`` slice for this frame, carrying any augmentations from
        ``update_plane_sfm_points``). Colors per-plane via ``plane_to_color`` so
        grouped planes share their bright group color across frames and singleton
        planes get a unique darker color. Planes not in ``plane_to_color`` are skipped.

        Returns True on success. File path: ``out_pts / "{keyframe_name}-sfm-planes.ply"``.
        """
        if not frame_entries:
            return False

        all_points: list[np.ndarray] = []
        all_colors: list[np.ndarray] = []
        for entry in frame_entries:
            sfm_ids = entry.sfm_point_ids
            if sfm_ids is None or len(sfm_ids) == 0:
                continue
            color = plane_to_color.get((int(fid), int(entry.pid)))
            if color is None:
                continue
            try:
                xyz = self.ci.get_points3d_xyz(sfm_ids)
            except ValueError as exc:
                logger.debug("Frame %d plane %d: skipping sfm-cloud (%s)", int(fid), int(entry.pid), exc)
                continue
            if xyz.shape[0] == 0:
                continue
            colors = np.broadcast_to(color, (xyz.shape[0], 3)).astype(np.uint8, copy=True)
            all_points.append(xyz)
            all_colors.append(colors)

        if not all_points:
            return False

        points = np.concatenate(all_points, axis=0).reshape(-1, 3)
        colors = np.concatenate(all_colors, axis=0).reshape(-1, 3)
        keyframe_name = self.ci.get_frame_info(fid)["keyframe_name"]
        out_path = self.conf.out_pts / f"{keyframe_name}-sfm-planes.ply"
        utils.save_point_cloud(points, colors, None, out_path)
        return True

    @staticmethod
    def _log_merge_stage_times(stage_times: dict[str, float], total_elapsed: float) -> None:
        """Log the per-stage timing breakdown for plane merge."""
        if not stage_times:
            logger.info("Plane merge total: %.2fs", total_elapsed)
            return
        accounted = sum(stage_times.values())
        parts = sorted(stage_times.items(), key=lambda kv: -kv[1])
        formatted = ", ".join(f"{k}={v:.2f}s" for k, v in parts)
        logger.info(
            "Plane merge timings (total=%.2fs, accounted=%.2fs): %s",
            total_elapsed,
            accounted,
            formatted,
        )

    @staticmethod
    def _plane_normal_dot(plane_a: np.ndarray, plane_b: np.ndarray) -> float:
        n1 = plane_a[:3].astype(np.float32)
        n2 = plane_b[:3].astype(np.float32)
        n1_norm = np.linalg.norm(n1)
        n2_norm = np.linalg.norm(n2)
        if n1_norm <= 0.0 or n2_norm <= 0.0:
            return 0.0
        return float(np.dot(n1 / n1_norm, n2 / n2_norm))

    def _collect_plane_observations_one_frame(
        self,
        fid: int,
        min_inliers: int,
    ) -> tuple[int, list[dict[str, Any]], dict[str, Any] | None]:
        """Process one frame: return (fid, observations for frame, frame_cache entry or None)."""
        try:
            dd = self.get_depth_data(fid)
            if dd is None:
                return (fid, [], None)
            if dd.dmap is None or dd.nmap is None or dd.plane_id_map is None or dd.planes is None:
                return (fid, [], None)
            frame_info = self.ci.get_frame_info(fid)
            world_points = utils.depth_map_to_world_points(frame_info, dd.dmap, self.conf.projection)
            plane_id_map = dd.plane_id_map
            planes = dd.planes
            h, w = dd.dmap.shape
            rays_cam = depth_data.dmap_pixel_rays(self.conf.projection, frame_info, w, h).reshape(h, w, 3)
            cache_entry: dict[str, Any] = {
                "frame_info": frame_info,
                "world_points": world_points,
                "plane_id_map": plane_id_map,
                "planes": planes,
                "rays_cam": rays_cam,
            }
            obs_list: list[dict[str, Any]] = []
            for pid, plane in enumerate(planes):
                mask = plane_id_map == pid
                size = int(mask.sum())
                if size < min_inliers:
                    continue
                points = world_points[mask]
                obs_list.append(
                    {
                        "id": len(obs_list),
                        "fid": fid,
                        "pid": pid,
                        "plane": np.asarray(plane, dtype=np.float32),
                        "mask": mask,
                        "points": points,
                        "size": size,
                    }
                )
            return (fid, obs_list, cache_entry)
        finally:
            self._depthdata_cache.unpin_thread()

    def _collect_plane_observations(
        self,
        min_inliers: int,
        frame_ids: list[int] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[int, list[int]], dict[int, dict[str, Any]]]:
        observations: list[dict[str, Any]] = []
        per_frame_obs: dict[int, list[int]] = {}
        frame_cache: dict[int, dict[str, Any]] = {}

        logger.info("Plane refinement: collecting observations")
        try:
            fids = list(frame_ids) if frame_ids is not None else self.known_frame_ids()
            if not fids:
                return observations, per_frame_obs, frame_cache

            parallel_executor = ParallelExecutor(max_workers=self.conf.max_workers)
            results = parallel_executor.run_in_parallel(
                self._collect_plane_observations_one_frame,
                item_list=fids,
                progress_desc="Collecting plane observations",
                silent=True,
                min_inliers=min_inliers,
            )

            for result in results or []:
                if result is None:
                    continue
                fid, obs_list, cache_entry = result
                if cache_entry is not None:
                    frame_cache[fid] = cache_entry
                for obs in obs_list:
                    obs["id"] = len(observations)
                    observations.append(obs)
                    per_frame_obs.setdefault(fid, []).append(obs["id"])
            return observations, per_frame_obs, frame_cache
        finally:
            self._depthdata_cache.unpin_thread()

    def _build_frame_chunks(self) -> list[list[int]]:
        """
        Partition frames into disjoint chunks. A frame may join a chunk only if it is mutually
        in the top-`n_neighbors` lists with some frame already in the chunk and its camera center
        is within `plane_refinement_max_chunk_distance_m` of the mean camera center of frames
        already in the chunk (no spatial limit when that value is <= 0).
        Each chunk has at most `max_frames` frames.
        """
        all_fids = self.known_frame_ids()
        max_frames = max(100, int(self.conf.max_cache_frames * 0.9))
        if len(all_fids) <= max_frames or self.conf.max_cache_frames == 0:
            return [all_fids]

        center_th = self.conf.plane_refinement_max_chunk_distance_m
        use_center = center_th > 0.0

        centers: dict[int, np.ndarray] = {}
        for fid in all_fids:
            centers[fid] = np.asarray(self.ci.get_frame_info(fid)["c"], dtype=np.float64)

        neighbor_sets: dict[int, set[int]] = {}
        all_fids_set = set(all_fids)
        for fid in all_fids:
            neighbors = self.ci.get_frame_neighbors(fid)[: self.conf.n_neighbors]
            # Only keep neighbors that exist in known frame ids.
            neighbor_sets[fid] = {n for n in neighbors if n in all_fids_set}
        # Symmetric adjacency: mutual top-n neighbors only (same predicate as the old inner loop).
        mutual_adj: dict[int, set[int]] = {
            fid: {g for g in neighbor_sets[fid] if fid in neighbor_sets.get(g, set())} for fid in all_fids
        }

        unassigned = set(all_fids)
        chunks: list[list[int]] = []
        while unassigned:
            seed = min(unassigned)
            chunk = [seed]
            unassigned.remove(seed)
            sum_centers = np.asarray(centers[seed], dtype=np.float64).copy()
            grew = True
            while grew and len(chunk) < max_frames:
                grew = False
                pool: set[int] = set()
                for a in chunk:
                    pool |= mutual_adj[a] & unassigned
                if not pool:
                    break
                if use_center:
                    chunk_mean = sum_centers / len(chunk)
                    valid = [f for f in pool if float(np.linalg.norm(centers[f] - chunk_mean)) <= center_th]
                else:
                    valid = list(pool)
                if not valid:
                    break
                f = min(valid)
                chunk.append(f)
                sum_centers += centers[f]
                unassigned.remove(f)
                grew = True
            chunks.append(chunk)

        logger.info(
            "Plane refinement: built %d disjoint chunks (max %d frames/chunk, %d frames total)",
            len(chunks),
            max_frames,
            len(all_fids),
        )

        def _chunk_mean_center(fids: list[int]) -> np.ndarray:
            return cast(np.ndarray, np.mean([centers[f] for f in fids], axis=0))

        # Merge undersized chunks into the spatially closest other chunk (mean camera center),
        # repeatedly taking the smallest chunk first.
        min_chunk_frames = 20
        while len(chunks) >= 2:
            small_indices = [i for i, ch in enumerate(chunks) if len(ch) < min_chunk_frames]
            if not small_indices:
                break
            si = min(small_indices, key=lambda i: (len(chunks[i]), i))
            c_small = _chunk_mean_center(chunks[si])
            best_j = min(
                (j for j in range(len(chunks)) if j != si),
                key=lambda j: float(np.linalg.norm(c_small - _chunk_mean_center(chunks[j]))),
            )
            merged = sorted(chunks[si] + chunks[best_j])
            lo, hi = (si, best_j) if si < best_j else (best_j, si)
            chunks[lo] = merged
            del chunks[hi]

        return chunks

    def _refine_plane_chunk(
        self,
        chunk_fids: list[int],
        min_inliers: int,
        merge_angle_deg: float,
        merge_dist: float,
        plane_dist_th: float,
        min_overlap_ratio: float,
        min_overlap_points: int,
        max_center_dist_m: float,
        max_camera_dist_m: float,
        max_point_move_m: float,
        stage_times: dict[str, float],
    ) -> tuple[int, int, int, int, int, int]:
        """
        Run match → refit → map update → outlier filter → save clouds for one chunk, then persist depthdata.

        Returns (n_obs, n_groups, n_matches, updated_pixels, outlier_planes, outlier_pixels).
        """
        chunk_total_obs = 0
        chunk_groups = 0
        chunk_matches = 0
        chunk_updated = 0
        chunk_op = 0
        chunk_opx = 0

        stage_start = time.perf_counter()
        observations, per_frame_obs, frame_cache = self._collect_plane_observations(min_inliers, frame_ids=chunk_fids)
        if not observations:
            stage_times.setdefault("collect_observations", 0)
            stage_times["collect_observations"] += time.perf_counter() - stage_start
            return 0, 0, 0, 0, 0, 0

        stage_times.setdefault("collect_observations", 0)
        stage_times["collect_observations"] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        groups, n_matches, _it, _ip = self._match_plane_groups(
            observations,
            per_frame_obs,
            frame_cache,
            merge_angle_deg,
            plane_dist_th,
            min_overlap_ratio,
            min_overlap_points,
            max_center_dist_m,
            max_camera_dist_m,
        )
        min_merged_planes = 3
        group_infos = self._refit_groups(groups, observations, frame_cache, min_merged_planes)
        stage_times.setdefault("match_and_merge", 0)
        stage_times["match_and_merge"] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        plane_group_map, group_colors = self._build_plane_group_map(group_infos, observations)
        stage_times.setdefault("build_group_map", 0)
        stage_times["build_group_map"] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        updated_pixels = self._update_maps_from_groups(group_infos, observations, frame_cache, max_point_move_m)
        stage_times.setdefault("update_maps", 0)
        stage_times["update_maps"] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        op, opx = self._filter_outlier_planes(group_infos, observations, merge_angle_deg, 4 * merge_dist)
        stage_times.setdefault("filter_outliers", 0)
        stage_times["filter_outliers"] += time.perf_counter() - stage_start

        chunk_total_obs = len(observations)
        chunk_groups = len(group_infos)
        chunk_matches = n_matches
        chunk_updated = updated_pixels
        chunk_op = op
        chunk_opx = opx

        stage_start = time.perf_counter()
        self._save_refined_clouds(group_infos, plane_group_map, group_colors)
        stage_times.setdefault("save_refined_clouds", 0)
        stage_times["save_refined_clouds"] += time.perf_counter() - stage_start

        for fid in chunk_fids:
            if self.has_frame(fid):
                self.save_depthdata(fid)

        return chunk_total_obs, chunk_groups, chunk_matches, chunk_updated, chunk_op, chunk_opx

    def _inlier_ratio(
        self,
        src_points: np.ndarray,
        dst_fid: int,
        dst_plane: np.ndarray,
        dst_plane_id_map: np.ndarray,
        plane_dist_th: float,
        frame_cache: dict[int, dict[str, Any]],
        rng: np.random.Generator,
    ) -> tuple[float, int]:
        if src_points.size == 0:
            return 0.0, 0
        points = src_points
        if points.shape[0] > MAX_INLIER_SAMPLE_POINTS:
            sample_idx = rng.choice(points.shape[0], size=MAX_INLIER_SAMPLE_POINTS, replace=False)
            points = points[sample_idx]
        frame_info = frame_cache[dst_fid]["frame_info"]
        h, w = dst_plane_id_map.shape
        uvd, valid_proj = depth_data.world_to_uvd(self.conf.projection, points, frame_info, w, h)
        iu = np.where(valid_proj, uvd[:, 0], -1).astype(int)
        iv = np.where(valid_proj, uvd[:, 1], -1).astype(int)
        valid = valid_proj & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        if not np.any(valid):
            return 0.0, 0
        points = points[valid]
        n = dst_plane[:3].astype(np.float32)
        d = dst_plane[3]
        norm = np.linalg.norm(n)
        if norm > 0.0:
            n = n / norm
            d = d / norm
        signed_dist = points @ n + d
        inliers = np.abs(signed_dist) <= plane_dist_th
        hit_count = int(inliers.sum())
        ratio = hit_count / points.shape[0]
        return ratio, hit_count

    def _passes_cheap_checks(
        self,
        pair: tuple[int, int],
        observations: list[dict[str, Any]],
        merge_angle_deg: float,
        max_center_dist_m: float,
    ) -> bool:
        """Cheap checks for one candidate pair: align plane normals (flip so dot >= 0), then angle and plane-center dist."""
        obs_idx, cand_idx = pair
        obs = observations[obs_idx]
        cand = observations[cand_idx]
        na = obs["plane"][:3].astype(np.float64)
        da = obs["plane"][3]
        nb = cand["plane"][:3].astype(np.float64).copy()
        db = float(cand["plane"][3])
        dot = np.dot(na, nb)
        if dot < 0.0:
            nb = -nb
            db = -db
            dot = -dot
        angle_deg = np.degrees(np.arccos(np.clip(dot, 0.0, 1.0)))
        if angle_deg > merge_angle_deg:
            return False
        norm_a = np.linalg.norm(na)
        norm_b = np.linalg.norm(nb)
        if norm_a <= 1e-12 or norm_b <= 1e-12:
            return False
        center_a = -da * na / norm_a
        center_b = -db * nb / norm_b
        if np.linalg.norm(center_a - center_b) > max_center_dist_m:
            return False
        return True

    def _should_merge_pair(
        self,
        pair: tuple[int, int],
        observations: list[dict[str, Any]],
        frame_cache: dict[int, dict[str, Any]],
        plane_dist_th: float,
        min_overlap_ratio: float,
        min_overlap_points: int,
    ) -> bool:
        """Compute whether two observations (passing cheap checks) should be merged. Used in parallel phase; deterministic per pair via seeded RNG."""
        obs_idx, cand_idx = pair
        obs = observations[obs_idx]
        cand = observations[cand_idx]
        fid, nid = obs["fid"], cand["fid"]
        src_plane = obs["plane"]
        rng = np.random.default_rng(seed=((obs_idx * 131071 + cand_idx) % (2**32)))
        if len(obs["points"]) < len(cand["points"]):
            ratio_ab, hit_count_ab = self._inlier_ratio(
                obs["points"],
                nid,
                cand["plane"],
                frame_cache[nid]["plane_id_map"],
                plane_dist_th,
                frame_cache,
                rng,
            )
            if ratio_ab < min_overlap_ratio or hit_count_ab < min_overlap_points:
                return False
        else:
            ratio_ba, hit_count_ba = self._inlier_ratio(
                cand["points"],
                fid,
                src_plane,
                frame_cache[fid]["plane_id_map"],
                plane_dist_th,
                frame_cache,
                rng,
            )
            if ratio_ba < min_overlap_ratio or hit_count_ba < min_overlap_points:
                return False
        return True

    def _match_plane_groups(
        self,
        observations: list[dict[str, Any]],
        per_frame_obs: dict[int, list[int]],
        frame_cache: dict[int, dict[str, Any]],
        merge_angle_deg: float,
        plane_dist_th: float,
        min_overlap_ratio: float,
        min_overlap_points: int,
        max_center_dist_m: float,
        max_camera_dist_m: float,
    ) -> tuple[dict[int, list[int]], int, int, int]:
        n_obs = len(observations)
        parent = list(range(n_obs))
        cam_centers = {
            fid: depth_data.frame_pose(self.conf.projection, frame_cache[fid]["frame_info"])[2] for fid in frame_cache
        }

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra = find(a)
            rb = find(b)
            if ra != rb:
                parent[rb] = ra

        try:
            logger.info("Plane refinement: matching and merging planes across neighbors")

            # Phase 1: build potential pairs (obs from frame fid, cand from neighbor frame nid), then parallel cheap checks.
            candidate_pairs: list[tuple[int, int]] = []
            for obs_idx, obs in enumerate(observations):
                fid = obs["fid"]
                fid_dd = self.get_depth_data(fid)
                if fid_dd is None:
                    continue
                try:
                    for nid in fid_dd.neighbor_frame_ids[:10]:
                        if not self.has_frame(nid):
                            continue
                        if max_camera_dist_m > 0 and (
                            fid not in cam_centers
                            or nid not in cam_centers
                            or np.linalg.norm(cam_centers[fid] - cam_centers[nid]) > max_camera_dist_m
                        ):
                            continue

                        for cand_idx in per_frame_obs.get(nid, []):
                            if cand_idx != obs_idx:
                                pair = (obs_idx, cand_idx)
                                if not self._passes_cheap_checks(
                                    pair, observations, merge_angle_deg, max_center_dist_m
                                ):
                                    continue
                                candidate_pairs.append(pair)
                finally:
                    self._depthdata_cache.unpin(fid)

            # Phase 2 (parallel): compute whether each candidate pair should be merged (inlier + joint plane).
            inlier_tests = len(candidate_pairs)
            allow_merge_results: list[bool | None] = []
            if candidate_pairs:
                parallel_executor = ParallelExecutor(max_workers=self.conf.max_workers)
                allow_merge_results = parallel_executor.run_in_parallel(
                    self._should_merge_pair,
                    item_list=candidate_pairs,
                    progress_desc="Matching plane pairs (inlier + joint check)",
                    silent=True,
                    observations=observations,
                    frame_cache=frame_cache,
                    plane_dist_th=plane_dist_th,
                    min_overlap_ratio=min_overlap_ratio,
                    min_overlap_points=min_overlap_points,
                )

            # Phase 3 (sequential): apply unions for pairs that passed.
            n_matches = 0
            inlier_passes = 0
            results = allow_merge_results or []
            for i, (obs_idx, cand_idx) in enumerate(candidate_pairs):
                allow = results[i] if i < len(results) else None
                if allow is True:
                    inlier_passes += 1
                    union(obs_idx, cand_idx)
                    n_matches += 1

            if self.conf.verbose:
                logger.info("Plane refinement: inlier tests=%d passes=%d", inlier_tests, inlier_passes)

            groups: dict[int, list[int]] = {}
            for idx in range(n_obs):
                root = find(idx)
                groups.setdefault(root, []).append(idx)
            return groups, n_matches, inlier_tests, inlier_passes
        finally:
            self._depthdata_cache.unpin_thread()

    def _refit_groups(
        self,
        groups: dict[int, list[int]],
        observations: list[dict[str, Any]],
        frame_cache: dict[int, dict[str, Any]],
        min_merged_planes: int,
    ) -> list[dict[str, Any]]:
        group_infos: list[dict[str, Any]] = []
        group_list = list(groups.values())
        for group_indices in group_list:
            group_points = [
                observations[idx]["points"] for idx in group_indices if observations[idx]["points"].size > 0
            ]
            if not group_points:
                continue
            points = np.concatenate(group_points, axis=0)
            plane = plane_from_points(points)
            if plane is None:
                continue
            ref_plane = observations[group_indices[0]]["plane"]
            if self._plane_normal_dot(plane, ref_plane) < 0.0:
                plane = plane.copy()
                plane *= -1

            group_infos.append(
                {
                    "indices": group_indices,
                    "plane": plane,
                    "merged": len(group_indices) >= min_merged_planes,
                }
            )
        return group_infos

    def _build_plane_group_map(
        self, group_infos: list[dict[str, Any]], observations: list[dict[str, Any]]
    ) -> tuple[dict[int, dict[int, int]], np.ndarray]:
        plane_group_map: dict[int, dict[int, int]] = {}
        color_rng = np.random.default_rng(0)
        group_colors = color_rng.integers(0, 256, size=(len(group_infos), 3), dtype=np.uint8)
        for group_idx, group in enumerate(group_infos):
            for obs_idx in group["indices"]:
                obs = observations[obs_idx]
                plane_group_map.setdefault(obs["fid"], {})[obs["pid"]] = group_idx
        return plane_group_map, group_colors

    def _compute_group_map_updates(
        self,
        group: dict[str, Any],
        observations: list[dict[str, Any]],
        frame_cache: dict[int, dict[str, Any]],
        max_point_move_m: float,
    ) -> list[dict[str, Any]]:
        """Compute map updates for one group (ray-plane hit, depth, normal). Returns list of patches to apply; does not modify cached DepthData."""
        patches: list[dict[str, Any]] = []
        plane = group["plane"]
        for obs_idx in group["indices"]:
            obs = observations[obs_idx]
            fid = obs["fid"]
            mask = obs["mask"]
            if not np.any(mask):
                continue
            frame_info = frame_cache[fid]["frame_info"]
            R64, tvec64, cam_center64 = depth_data.frame_pose(self.conf.projection, frame_info)
            R = R64.astype(np.float32)
            tvec = tvec64.astype(np.float32)
            cam_center = cam_center64.astype(np.float32)
            ref_points = obs["points"]
            if ref_points.size == 0:
                continue
            plane_frame = orient_plane_to_camera(plane, cam_center, ref_points[0])
            n = plane_frame[:3]
            d = plane_frame[3]
            rays_cam = frame_cache[fid]["rays_cam"][mask]
            rays_world = rays_cam @ R
            ray_norm = np.linalg.norm(rays_world, axis=1, keepdims=True)
            rays_world = rays_world / np.maximum(ray_norm, 1e-8)
            denom = rays_world @ n
            valid_ray = np.abs(denom) > 1e-8
            t_hit = np.full(denom.shape, np.nan, dtype=np.float32)
            t_hit[valid_ray] = -(cam_center @ n + d) / denom[valid_ray]
            valid_ray = valid_ray & (t_hit > 0.0)
            if not np.any(valid_ray):
                continue
            points = cam_center + rays_world * t_hit[:, np.newaxis]
            original_points = obs["points"]
            move_dist = np.linalg.norm(points - original_points, axis=1)
            valid_ray_geom = valid_ray.copy()
            valid_ray = valid_ray & (move_dist <= max_point_move_m)
            if not np.any(valid_ray):
                continue
            cam_pts = points @ R.T + tvec
            depth_vals = depth_data.cam_to_dmap_depth(self.conf.projection, cam_pts).astype(np.float32)
            mask_indices = np.where(mask)
            valid_mask = np.zeros_like(mask, dtype=bool)
            valid_mask[mask_indices] = valid_ray
            zero_ray_mask = ~valid_ray_geom
            zero_mask = np.zeros_like(mask, dtype=bool)
            zero_mask[mask_indices] = zero_ray_mask
            patches.append(
                {
                    "fid": fid,
                    "valid_mask": valid_mask,
                    "depth_vals": depth_vals[valid_ray],
                    "zero_mask": zero_mask if np.any(zero_ray_mask) else None,
                    "n": n,
                    "updated_count": int(valid_ray.sum()),
                }
            )
        return patches

    def _update_maps_from_groups(
        self,
        group_infos: list[dict[str, Any]],
        observations: list[dict[str, Any]],
        frame_cache: dict[int, dict[str, Any]],
        max_point_move_m: float,
    ) -> int:
        logger.info("Plane refinement: updating maps from %d groups", len(group_infos))
        all_patches: list[dict[str, Any]] = []
        parallel_executor = ParallelExecutor(max_workers=self.conf.max_workers)
        patch_lists = parallel_executor.run_in_parallel(
            self._compute_group_map_updates,
            item_list=group_infos,
            progress_desc="Updating maps from refined planes",
            silent=True,
            observations=observations,
            frame_cache=frame_cache,
            max_point_move_m=max_point_move_m,
        )
        for pl in patch_lists or []:
            if pl is not None:
                all_patches.extend(pl)

        updated_pixels = 0
        try:
            for patch in all_patches:
                fid = patch["fid"]
                dd = self.get_depth_data(fid)
                if dd is None or dd.dmap is None or dd.nmap is None:
                    continue
                try:
                    valid_mask = patch["valid_mask"]
                    depth_vals = patch["depth_vals"]
                    dd.dmap[valid_mask] = depth_vals
                    if patch["zero_mask"] is not None:
                        zero_mask = patch["zero_mask"]
                        dd.dmap[zero_mask] = 0.0
                        if dd.nmap is not None:
                            dd.nmap[zero_mask] = 0.0
                    if dd.nmap is not None:
                        dd.nmap[valid_mask] = patch["n"]
                    updated_pixels += patch["updated_count"]
                finally:
                    self._depthdata_cache.unpin(fid)
            return updated_pixels
        finally:
            self._depthdata_cache.unpin_thread()

    def _filter_outlier_planes(
        self,
        group_infos: list[dict[str, Any]],
        observations: list[dict[str, Any]],
        merge_angle_deg: float,
        merge_dist: float,
    ) -> tuple[int, int]:
        if not self.conf.filter_outlier_planes:
            return 0, 0

        def aligned_plane(
            plane_a: np.ndarray, plane_b: np.ndarray
        ) -> tuple[np.ndarray, float, np.ndarray, float, float]:
            n1 = plane_a[:3].astype(np.float32)
            d1 = plane_a[3]
            n2 = plane_b[:3].astype(np.float32)
            d2 = plane_b[3]
            dot = np.dot(n1, n2)
            if dot < 0.0:
                n2 = -n2
                d2 = -d2
                dot = -dot
            return n1, d1, n2, d2, dot

        logger.info(
            "Plane refinement: filtering outliers (merged groups=%d)", sum(1 for g in group_infos if g["merged"])
        )
        try:
            merged_planes = [g["plane"] for g in group_infos if g["merged"]]
            outlier_planes = 0
            outlier_pixels = 0
            with ProgressLogger(
                len(group_infos), every_n=len(group_infos) // 20, desc="Filtering outlier planes", logger=logger
            ) as progress:
                for group in group_infos:
                    if group["merged"] or not merged_planes:
                        progress.update()
                        continue
                    plane = group["plane"]
                    is_close = False
                    for ref_plane in merged_planes:
                        _, _, _, _, dot = aligned_plane(plane, ref_plane)
                        angle_deg = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
                        if angle_deg > merge_angle_deg:
                            continue
                        n1, d1, n2, d2, _ = aligned_plane(plane, ref_plane)
                        if abs(d1 - d2) <= merge_dist:
                            is_close = True
                            break
                    if is_close:
                        progress.update()
                        continue
                    outlier_planes += 1
                    for obs_idx in group["indices"]:
                        obs = observations[obs_idx]
                        fid = obs["fid"]
                        mask = obs["mask"]
                        if not np.any(mask):
                            continue
                        dd = self.get_depth_data(fid)
                        if dd is None or dd.dmap is None:
                            continue
                        try:
                            dd.dmap[mask] = 0.0
                            if dd.nmap is not None:
                                dd.nmap[mask] = 0.0
                            if dd.valid_mask is not None:
                                dd.valid_mask[mask] = False
                            if dd.plane_id_map is not None:
                                dd.plane_id_map[mask] = -1
                            outlier_pixels += int(mask.sum())
                        finally:
                            self._depthdata_cache.unpin(fid)
                    progress.update()
            return outlier_planes, outlier_pixels
        finally:
            self._depthdata_cache.unpin_thread()

    def _invalidate_unassigned_pixels(self) -> int:
        logger.info("Plane refinement: invalidating unassigned pixels")
        dist_th = 5 * self.conf.plane_refinement_plane_dist_th
        unassigned_pixels = 0
        try:
            for fid in self.known_frame_ids():
                dd = self.get_depth_data(fid)
                if dd is None:
                    continue
                try:
                    if dd.plane_id_map is None or dd.dmap is None:
                        continue
                    mask = dd.plane_id_map < 0
                    if not np.any(mask):
                        continue
                    # Collect planes from current and neighbor frames (all in world coordinates).
                    planes: list[np.ndarray] = []
                    if dd.planes is not None:
                        planes.extend(dd.planes)
                    for nid in dd.neighbor_frame_ids:
                        neighbor = self.get_depth_data(nid)
                        if neighbor is None or neighbor.planes is None:
                            continue
                        try:
                            planes.extend(neighbor.planes)
                        finally:
                            self._depthdata_cache.unpin(nid)
                    if not planes:
                        continue
                    frame_info = self.ci.get_frame_info(fid)
                    points = utils.depth_map_to_world_points(frame_info, dd.dmap, self.conf.projection)
                    pts = points[mask].reshape(-1, 3)
                    if pts.size == 0:
                        continue
                    min_dist = np.full(pts.shape[0], np.inf, dtype=np.float32)
                    for plane in planes:
                        n = plane[:3].astype(np.float32)
                        d = plane[3]
                        norm = np.linalg.norm(n)
                        if norm > 0.0:
                            n = n / norm
                            d = d / norm
                        dist = np.abs(pts @ n + d)
                        min_dist = np.minimum(min_dist, dist.astype(np.float32))
                    close = min_dist <= dist_th
                    if not np.any(close):
                        continue
                    mask_indices = np.where(mask)
                    close_mask = np.zeros_like(mask, dtype=bool)
                    close_mask[mask_indices] = close
                    dd.dmap[close_mask] = 0.0
                    if dd.nmap is not None:
                        dd.nmap[close_mask] = 0.0
                    if dd.valid_mask is not None:
                        dd.valid_mask[close_mask] = False
                    unassigned_pixels += int(close.sum())
                finally:
                    self._depthdata_cache.unpin(fid)
            return unassigned_pixels
        finally:
            self._depthdata_cache.unpin_thread()

    def _save_refined_clouds(
        self,
        group_infos: list[dict[str, Any]],
        plane_group_map: dict[int, dict[int, int]],
        group_colors: np.ndarray,
    ) -> None:
        if not self.conf.save_refined_clouds:
            return
        logger.info("Plane refinement: saving refined point clouds")
        self.conf.out_pts.mkdir(parents=True, exist_ok=True)
        merged_group_ids = {idx for idx, group in enumerate(group_infos) if group["merged"]}
        if not merged_group_ids:
            logger.info("Plane refinement: no merged groups to save")
            return
        try:
            fids = self.known_frame_ids()
            with ProgressLogger(len(fids), every_n=50, desc="Saving refined clouds", logger=logger) as progress:
                for fid in fids:
                    if not self.has_frame(fid):
                        progress.update()
                        continue
                    dd = self.get_depth_data(fid)
                    if dd is None:
                        progress.update()
                        continue
                    try:
                        if dd.dmap is None or dd.img is None:
                            progress.update()
                            continue
                        frame_info = self.ci.get_frame_info(fid)
                        dmap = dd.dmap
                        valid = dmap > 0
                        if not np.any(valid):
                            progress.update()
                            continue
                        if dd.plane_id_map is None:
                            progress.update()
                            continue
                        plane_map = plane_group_map.get(fid)
                        if not plane_map:
                            progress.update()
                            continue
                        group_id_map = np.full(dd.plane_id_map.shape, -1, dtype=np.int32)
                        for pid, gid in plane_map.items():
                            group_id_map[dd.plane_id_map == pid] = gid
                        keep_mask = np.isin(group_id_map, list(merged_group_ids))
                        valid = valid & keep_mask
                        if not np.any(valid):
                            progress.update()
                            continue
                        group_ids = group_id_map[valid]
                        points = utils.depth_map_to_world_points(frame_info, dmap, self.conf.projection)[valid]
                        if self.conf.use_group_colors:
                            colors = group_colors[group_ids]
                        else:
                            colors = dd.img[valid].reshape(-1, 3)
                        normals = None
                        if dd.nmap is not None:
                            normals = dd.nmap[valid].reshape(-1, 3)
                        out_path = self.conf.out_pts / f"{dd.image_name()}-refined.ply"
                        utils.save_point_cloud(points.reshape(-1, 3), colors, normals, out_path)
                        progress.update()
                    finally:
                        self._depthdata_cache.unpin(fid)
        finally:
            self._depthdata_cache.unpin_thread()

    def refine_depthmaps_via_planes(self) -> None:
        """
        Refine the depth maps via the estimated planes by checking their consistency.
        idea here is to keep merging planes across different frames starting from the most
        consistent (with good overlap) planes by updating the plane equation (via ransac)
        from the joint set of points (and then update depth and normal maps from the estimated
        plane for those point locations). Then reject other planes that are close or parallel
        to the reliable planes and project to consistent plane image area

        Once we have done with the reinfement, we update the depth and normal maps for the points
        that are assigned to the planes.
        """
        logger.info("Plane refinement: processing %d frames", len(self.known_frame_ids()))

        stage_times: dict[str, float] = {}
        stage_start = time.perf_counter()

        # Stage 1: configure thresholds for cross-frame plane matching.
        merge_angle_deg = self.conf.plane_refinement_merge_angle_deg
        merge_dist = self.conf.plane_refinement_merge_dist
        plane_dist_th = self.conf.plane_refinement_plane_dist_th
        min_inliers = self.conf.plane_refinement_min_inliers
        min_overlap_ratio = self.conf.plane_refinement_min_overlap_ratio
        min_overlap_points = self.conf.plane_refinement_min_overlap_points
        max_center_dist_m = self.conf.plane_refinement_max_center_dist_m
        max_camera_dist_m = self.conf.plane_refinement_max_camera_dist_m
        max_point_move_m = self.conf.plane_refinement_max_point_move_m
        stage_times["config"] = time.perf_counter() - stage_start

        total_obs = 0
        total_groups = 0
        total_matches = 0
        total_updated_pixels = 0
        total_outlier_planes = 0
        total_outlier_pixels = 0

        chunks = self._build_frame_chunks()
        for chunk_idx, chunk_fids in enumerate(chunks):
            self._depthdata_cache.print_cache_state()
            logger.info(
                "Plane refinement: chunk %d / %d (%d frames)",
                chunk_idx + 1,
                len(chunks),
                len(chunk_fids),
            )
            chunk_refinement_completed_file = self.depthdata_folder / f"chunk_{chunk_idx}_refinement_completed"
            if chunk_refinement_completed_file.exists():
                logger.info("Chunk %d refinement already completed, skipping", chunk_idx)
                continue
            co, cg, cm, cu, cop, copx = self._refine_plane_chunk(
                chunk_fids,
                min_inliers,
                merge_angle_deg,
                merge_dist,
                plane_dist_th,
                min_overlap_ratio,
                min_overlap_points,
                max_center_dist_m,
                max_camera_dist_m,
                max_point_move_m,
                stage_times,
            )
            chunk_refinement_completed_file.touch()
            total_obs += co
            total_groups += cg
            total_matches += cm
            total_updated_pixels += cu
            total_outlier_planes += cop
            total_outlier_pixels += copx

        self._depthdata_cache.print_cache_state()
        logger.info(
            "Plane refinement: observations=%d groups=%d matches=%d updated_pixels=%d outlier_planes=%d outlier_pixels=%d",
            total_obs,
            total_groups,
            total_matches,
            total_updated_pixels,
            total_outlier_planes,
            total_outlier_pixels,
        )

        if self.conf.filter_unassigned_pixels:
            unassigned_pixels = self._invalidate_unassigned_pixels()
            logger.info("Plane refinement: invalidated %d unassigned pixels", unassigned_pixels)

        logger.info(
            "Plane refinement timing (s): %s",
            ", ".join(f"{k}={v:.3f}" for k, v in stage_times.items()),
        )


def fuse_depthmaps(conf: FusionConfig) -> None:
    logger.setLevel(conf.log_level)

    # convert thresholds given in metric_scale to colmap (not necessarily metric)'s scale
    if not np.isfinite(conf.metric_scale) or conf.metric_scale <= 0.0:
        raise ValueError(f"conf.metric_scale must be a finite positive value, got {conf.metric_scale!r}")
    conf.dmin = conf.dmin / conf.metric_scale
    conf.dmax = conf.dmax / conf.metric_scale
    conf.plane_clustering.dist_th = conf.plane_clustering.dist_th / conf.metric_scale
    conf.plane_clustering.merge_dist = conf.plane_clustering.merge_dist / conf.metric_scale
    conf.plane_clustering.sfm_refinement_dist_th = conf.plane_clustering.sfm_refinement_dist_th / conf.metric_scale
    conf.plane_refinement_plane_dist_th = conf.plane_refinement_plane_dist_th / conf.metric_scale
    conf.plane_refinement_max_center_dist_m = conf.plane_refinement_max_center_dist_m / conf.metric_scale
    conf.plane_refinement_max_camera_dist_m = conf.plane_refinement_max_camera_dist_m / conf.metric_scale
    conf.plane_refinement_max_point_move_m = conf.plane_refinement_max_point_move_m / conf.metric_scale
    conf.plane_refinement_max_chunk_distance_m = conf.plane_refinement_max_chunk_distance_m / conf.metric_scale
    conf.plane_refinement_merge_dist = conf.plane_refinement_merge_dist / conf.metric_scale
    conf.sfm_plane_assignment_dist_th = conf.sfm_plane_assignment_dist_th / conf.metric_scale
    conf.metric_scale = 1.0

    if not conf.colmap_folder.exists():
        raise FileNotFoundError(f"Colmap folder not found: {conf.colmap_folder}")

    logger.info("Initializing colmap interface")
    ci = colmap_interface.ColmapInterface(
        conf.dataset,
        model_path=conf.colmap_folder,
        image_folder=Path("images_cubemap"),
        panorama_folder=conf.image_folder,
        mask_folder=conf.mask_folder,
        segmentation_folder=conf.segmentation_folder,
        ignore_mask_ids=conf.ignore_mask_ids,
        n_min_tracks=3,
        metric_scale=1.0,  # do not apply metric_scale here, floors workflow expects the output as in input colmap scale
    )

    logger.info("Precomputing frame neighbors")
    start_time = time.time()
    ci.precompute_frame_neighbors(min_points=10)
    elapsed = time.time() - start_time
    logger.info(
        "Frame neighbors precomputed in %.2f seconds. %.2f seconds per frame",
        elapsed,
        elapsed / len(ci.frame_ids()),
    )

    validation_manager = ValidationManager(ci, conf)
    validation_manager.init(init_normals=True)

    if conf.plane_refinement_enabled:
        validation_manager.run_plane_clustering()
        if conf.plane_clustering.apply_plane_registration:
            validation_manager.merge_planes_across_frames_via_sfm()
        else:
            validation_manager.refine_depthmaps_via_planes()

    validation_manager.run(ci)

    # Export directly to scene_data (memory-efficient)
    scene_data = validation_manager.export_scene_data()

    if conf.export_ply:
        out_file = conf.out_file.with_suffix(".ply")
        logger.info(f"Saving pointcloud to {str(out_file)}")
        points, colors, normals = SceneInterface.export_points_colors_normals(scene_data)
        utils.save_point_cloud(points, colors, normals, out_file)

    logger.info(f"Saving pointcloud to {conf.out_file}")
    SceneInterface.save(conf.out_file, scene_data)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", type=Path, help="Path to the dataset folder")
    parser.add_argument(
        "--image_folder",
        "-i",
        type=Path,
        default="keyframes",
        help="Path to the image folder relative to dataset. default [keyframes]",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default="./", help="Path to the output folder relative to dataset. default [./]"
    )
    parser.add_argument(
        "--out_file",
        "-of",
        type=Path,
        default="scene_dense.mvs",
        help="Path to the output file relative to output folder. default [scene_dense.mvs]",
    )
    parser.add_argument(
        "--colmap_folder",
        "-c",
        type=Path,
        default="sparse",
        help="Path to the colmap folder relative to dataset default [sparse]",
    )
    parser.add_argument(
        "--metric_scale",
        type=float,
        default=1.0,
        help="Used to scale given metric plane clustering/refinement thresholds to colmap (not necessarily metric) units. Default: 1.0.",
    )
    parser.add_argument("--dmin", type=float, default=0.1, help="Minimum depth, default [0.1] (meters)")
    parser.add_argument("--dmax", type=float, default=10.0, help="Maximum depth, default [10.0] (meters)")
    parser.add_argument("--depth_var_th", type=float, default=0.04, help="Depth variance threshold, default [0.04]")
    parser.add_argument("--n_validity_th", type=int, default=2, help="Minimum number of valid points, default [2]")
    parser.add_argument("--n_neighbors", type=int, default=8, help="Number of neighbors, default [8]")
    parser.add_argument(
        "--max_workers", "-w", type=int, default=12, help="Number of max workers in parallel (default: 12)"
    )
    parser.add_argument(
        "--max_cache_frames",
        type=int,
        default=300,
        help="Max DepthData frames to keep in memory (0=unlimited). Use to reduce OOM on large scenes.",
    )
    parser.add_argument("--step_size", "-s", type=int, default=2, help="step size in sampling depthmaps")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output (default: False)")
    parser.add_argument(
        "--use_group_colors",
        action="store_true",
        help="Enable merged-plane group colors when saving refined clouds (default: False)",
    )
    parser.add_argument(
        "--filter_outliers",
        action="store_true",
        help="Enable filtering of unmerged planes far from merged planes (default: False)",
    )
    parser.add_argument(
        "--filter_unassigned_pixels",
        action="store_true",
        help="Enable filtering of unassigned pixels (default: False)",
    )
    parser.add_argument(
        "--save_refined_clouds",
        action="store_true",
        help="Save refined point clouds (default: False)",
    )
    parser.add_argument(
        "--disable_plane_refinement",
        action="store_true",
        help="Disable plane refinement (default: False)",
    )
    parser.add_argument(
        "--projection",
        choices=[p.value for p in DepthProjection],
        default=DepthProjection.EQUIRECTANGULAR.value,
        help="Camera projection model for the depth maps (default: equirectangular)",
    )
    args = parser.parse_args()

    if args.output.is_absolute():
        output_folder = args.output
    else:
        output_folder = (args.dataset / args.output).resolve()

    if args.image_folder.is_absolute():
        image_folder = args.image_folder
    else:
        image_folder = (args.dataset / args.image_folder).resolve()

    if args.colmap_folder.is_absolute():
        colmap_folder = args.colmap_folder
    else:
        colmap_folder = (args.dataset / args.colmap_folder).resolve()

    mask_folder = None
    segmentation_folder = None
    ignore_mask_ids = []

    if args.projection == "pinhole":
        mask_folder = args.dataset / "masks"
        if not mask_folder.exists():
            raise FileNotFoundError(f"Mask folder not found: {mask_folder}")
    else:
        segmentation_folder = args.dataset / "segmentations"
        if not segmentation_folder.exists():
            raise FileNotFoundError(f"Segmentations folder not found: {segmentation_folder}")
        ignore_mask_ids = mask_utils.get_ignore_mask_ids(segmentation_folder)

    conf = FusionConfig(
        dataset=args.dataset,
        colmap_folder=colmap_folder,
        image_folder=image_folder,
        out_folder=output_folder,
        out_file=output_folder / args.out_file,
        export_ply=True,
        dmap_folder=output_folder / "dmaps",
        out_pts=output_folder / "pts",
        metric_scale=args.metric_scale,
        dmin=args.dmin,
        dmax=args.dmax,
        depth_var_th=args.depth_var_th,
        n_validity_th=args.n_validity_th,
        n_neighbors=args.n_neighbors,
        max_workers=args.max_workers,
        mask_folder=mask_folder,
        segmentation_folder=segmentation_folder,
        ignore_mask_ids=ignore_mask_ids,
        max_cache_frames=args.max_cache_frames,
        step_size=args.step_size,
        verbose=args.verbose,
        use_group_colors=args.use_group_colors,
        save_refined_clouds=args.save_refined_clouds,
        filter_outlier_planes=args.filter_outliers,
        filter_unassigned_pixels=args.filter_unassigned_pixels,
        # plane_refinement_enabled=not args.disable_plane_refinement,
        projection=DepthProjection(args.projection),
        plane_clustering=PlaneClusterConfig(
            dataset=args.dataset,
            dmap_folder=output_folder / "dmaps",
            out_dir=output_folder / "plane_eval",
        ),
        plane_refinement_merge_angle_deg=5,
        plane_refinement_plane_dist_th=0.05,
        plane_refinement_min_inliers=300,
        plane_refinement_min_overlap_ratio=0.5,
        plane_refinement_min_overlap_points=100,
        plane_refinement_max_center_dist_m=2.0,
        plane_refinement_max_camera_dist_m=3.0,
        plane_refinement_max_point_move_m=0.5,
        plane_refinement_max_chunk_distance_m=5.0,
        log_level=logging.INFO,
    )
    if not conf.dmap_folder.exists():
        raise FileNotFoundError(f"Depth map folder not found: {conf.dmap_folder}")

    fuse_depthmaps(conf)
