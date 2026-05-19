import argparse
import dataclasses
import logging
import threading
import time
from dataclasses import dataclass
from dataclasses import field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from . import colmap_interface as colmap_interface
    from . import depth_data as depth_data
    from . import mask_utils as mask_utils
    from . import utils as utils
    from .parallel_executor import ParallelExecutor
    from .progress_logger import ProgressLogger
else:
    try:
        from . import colmap_interface
        from . import depth_data
        from . import mask_utils
        from . import utils
        from .parallel_executor import ParallelExecutor
        from .progress_logger import ProgressLogger
    except ImportError:  # Allow running as a script: python src/ml_utils/register_to_colmap.py
        import colmap_interface
        import depth_data
        import mask_utils
        import utils
        from parallel_executor import ParallelExecutor
        from progress_logger import ProgressLogger

# Canonical definition lives in colmap_interface (alongside projection helpers).
DepthProjection = colmap_interface.DepthProjection

logger = logging.getLogger(__name__)


class RegistrationMethod(str, Enum):
    """How a single depth-map frame was registered."""

    SFM = "sfm"
    DEPTHMAP = "depthmap-to-depthmap"


class RegistrationPipeline(str, Enum):
    """Overall registration pipeline algorithm."""

    SFM = "sfm"
    RELAXATION = "relaxation"


@dataclass
class RegistrationInfo:
    """Holds the result of a single depth-map registration (SfM or depthmap-to-depthmap)."""

    fid: int
    keyframe_name: str
    scale: float
    shift: float
    num_inliers: int
    inlier_ratio: float
    method: RegistrationMethod
    target_fid: int | None = None  # None for SfM registrations


@dataclass
class RegistrationConf:
    """All configuration required to run the depth-map registration pipeline."""

    # --- Paths ---
    dataset: Path
    image_folder: Path
    colmap_folder: Path
    out_folder: Path
    dmap_folder: Path
    ml_dmap_folder: Path
    out_pts: Path

    # set for the case where we have a binary mask
    mask_folder: Path | None
    # set for the case where we have classification results and labels as pixel values
    # ignore_mask_ids stores the values to be zeroed while extracting a mask
    segmentation_folder: Path | None
    ignore_mask_ids: list[int] = field(default_factory=list)

    # --- SfM ---
    n_min_tracks: int = 3

    # --- Masking ---
    width: int = 1024

    # --- Metric scale ---
    metric_scale: float = 1.0

    # --- Depth range ---
    dmin: float = 0.1
    dmax: float = 10.0

    # --- Scene bounding box ---
    scene_box_nb_neighbors: int = 20
    scene_box_outlier_std_ratio: float = 2.0
    filter_with_scene_box: bool = True

    # --- RANSAC / registration ---
    registration_max_iters: int = 1000
    registration_inlier_th: float = 0.04
    registration_early_exit: float = 0.95
    registration_min_inlier_count: int = 50
    registration_dmap_sample_points: int = 3000
    registration_max_shift: float = 0.4

    # --- Execution ---
    max_workers: int = 8
    save_registered_points: bool = False
    verbose: bool = False
    method: RegistrationPipeline = RegistrationPipeline.SFM
    projection: DepthProjection = DepthProjection.EQUIRECTANGULAR
    log_level: int = logging.INFO


class Registration:
    def __init__(self, conf: RegistrationConf):
        logger.info("Initializing registration")
        start_time_init = time.time()
        self.conf = conf
        if not self.conf.colmap_folder.exists():
            raise FileNotFoundError(f"Colmap folder not found: {conf.colmap_folder}")

        if conf.projection == DepthProjection.EQUIRECTANGULAR:
            ci_image_folder: Path = Path("images_cubemap")
            ci_panorama_folder: Path | None = conf.image_folder
        else:
            ci_image_folder = conf.image_folder
            ci_panorama_folder = None
        self.ci = colmap_interface.ColmapInterface(
            conf.dataset,
            model_path=conf.colmap_folder.relative_to(conf.dataset),
            image_folder=ci_image_folder,
            panorama_folder=ci_panorama_folder,
            mask_folder=conf.mask_folder,
            segmentation_folder=conf.segmentation_folder,
            ignore_mask_ids=conf.ignore_mask_ids,
            n_min_tracks=conf.n_min_tracks,
            metric_scale=1.0,  # do not apply metric_scale here, floors workflow expects the output as in input colmap scale
            verbose=conf.verbose,
        )
        self._parallel_executor = ParallelExecutor(max_workers=conf.max_workers)

        if self.conf.filter_with_scene_box:
            self.ci.compute_scene_bounding_box(
                nb_neighbors=self.conf.scene_box_nb_neighbors,
                std_ratio=self.conf.scene_box_outlier_std_ratio,
            )

        self.conf.dmap_folder.mkdir(parents=True, exist_ok=True)

        self.registration: dict[int, RegistrationInfo] = {}
        self.candidate_sfm_registrations: dict[int, RegistrationInfo] = {}
        self.candidate_dmap_registrations: dict[int, dict[int, RegistrationInfo]] = {}
        self.neighbors: dict[int, list[int]] = {}
        self.lock: threading.Lock = threading.Lock()

        start_time = time.time()
        self._populate_neighbor_lists()
        elapsed = time.time() - start_time
        logger.info(
            "Neighbor lists populated in %.2f seconds. %.2f seconds per image",
            elapsed,
            elapsed / len(self.ci.frame_ids()),
        )

        logger.info("Registration initialized in %.2f seconds", time.time() - start_time_init)

    def store_sfm_candidate(self, fid: int, reg_info: RegistrationInfo) -> None:
        """Thread-safe. Store an SfM registration result as a candidate (write-once)."""
        with self.lock:
            self.candidate_sfm_registrations.setdefault(fid, reg_info)

    def store_dmap_candidate(self, fid: int, reg_info: RegistrationInfo) -> None:
        """Thread-safe. Store a depthmap-to-depthmap candidate registration (write-once per fid/target_fid pair)."""
        assert reg_info.target_fid is not None
        with self.lock:
            inner = self.candidate_dmap_registrations.setdefault(fid, {})
            inner.setdefault(reg_info.target_fid, reg_info)

    def get_sfm_candidate(self, fid: int) -> RegistrationInfo | None:
        """Read-only. Return a previously stored dmap candidate, or None if absent."""
        return self.candidate_sfm_registrations.get(fid, None)

    def get_dmap_candidate(self, fid: int, target_fid: int) -> RegistrationInfo | None:
        """Read-only. Return a previously stored dmap candidate, or None if absent."""
        return self.candidate_dmap_registrations.get(fid, {}).get(target_fid)

    def get_best_dmap_candidate(self, fid: int) -> RegistrationInfo | None:
        """Read-only. Return the best stored dmap candidate, or None if absent."""
        candidates = self.candidate_dmap_registrations.get(fid)
        if not candidates:
            return None
        return max(candidates.values(), key=lambda r: r.inlier_ratio)

    def accept_sfm_registration(self, fid: int) -> None:
        """Promote the SfM candidate for fid into the accepted registration dict and save its depthmap."""
        self.registration[fid] = self.candidate_sfm_registrations[fid]
        self._save_depthmap(fid)

    def accept_dmap_registration(self, fid: int, target_fid: int) -> None:
        """Thread-safe. Promote a dmap candidate for fid into the accepted registration dict and save its depthmap."""
        with self.lock:
            self.registration[fid] = self.candidate_dmap_registrations[fid][target_fid]
        self._save_depthmap(fid)

    def _save_depthmap(self, fid: int) -> None:
        """Save the registered depthmap for fid to disk."""
        frame_info, depth_map = self.get_registered_depthmap(fid)
        if depth_map is None:
            return
        dmap_file = self.conf.dmap_folder / f"{frame_info['keyframe_name']}.npy"
        if not dmap_file.exists():
            np.save(dmap_file, depth_map)

    def get_sfm_candidate_frame_ids(self) -> list[int]:
        """Return the frame ids that have a stored SfM candidate registration."""
        return list(self.candidate_sfm_registrations.keys())

    def _populate_neighbor_lists(self) -> None:
        """
        Populate the neighbor lists for all the registered frames.
        """
        neighbors: dict[int, list[int]] = {}
        lock = threading.Lock()

        def _assign_neighbors(fid: int) -> None:
            result = self.ci.find_neighbor_frames(fid, min_points=30)
            with lock:
                neighbors[fid] = result

        self._parallel_executor.run_in_parallel_no_return(
            _assign_neighbors,
            item_list=self.ci.frame_ids(),
            progress_desc="Populating neighbor lists",
        )
        self.neighbors = neighbors

    def save(self) -> None:
        """
        Save the registration state.
        """
        utils.save_json(self.to_dict(), self.conf.out_folder / "registration_state.json")

    def to_dict(self) -> dict:
        return {
            "conf": dataclasses.asdict(self.conf),
            "registration": {fid: dataclasses.asdict(info) for fid, info in self.registration.items()},
            "neighbors": self.neighbors,
            "candidate_sfm_registrations": {
                fid: dataclasses.asdict(info) for fid, info in self.candidate_sfm_registrations.items()
            },
            "candidate_dmap_registrations": {
                fid: {target_fid: dataclasses.asdict(info) for target_fid, info in candidates.items()}
                for fid, candidates in self.candidate_dmap_registrations.items()
            },
        }

    def is_registered(self, fid: int) -> bool:
        """
        Check if the frame id is registered.
        Args:
            fid: int frame id
        Returns:
            bool: True if registered, False otherwise
        """
        return fid in self.get_registered_frame_ids()

    def get_registered_frame_ids(self) -> list[int]:
        """
        Get the list of frame ids that are registered.
        Returns:
            list[int] registered frame ids
        """
        return list(self.registration.keys())

    def get_unregistered_frame_ids(self) -> list[int]:
        """
        Get the list of frame ids that are not registered.
        Returns:
            list[int] unregistered frame ids
        """
        registered_set = set(self.get_registered_frame_ids())
        return [fid for fid in self.ci.frame_ids() if fid not in registered_set]

    def check_state(self) -> list[int]:
        """
        Check and report the final state.
        Returns:
            list[int] unregistered frame ids
        """
        unregistered_frame_ids = self.get_unregistered_frame_ids()
        num_frame_ids = len(self.ci.frame_ids())
        logger.info("Registered %d / %d depthmaps", num_frame_ids - len(unregistered_frame_ids), num_frame_ids)
        logger.info(
            "Unregistered depthmaps: %d/%d [ids: %s]",
            len(unregistered_frame_ids),
            num_frame_ids,
            unregistered_frame_ids,
        )
        return unregistered_frame_ids

    def find_neighbor_registered_frame_ids(self, fid: int) -> list[int]:
        """
        Return the frame ids of fid that have registered depthmaps in their neighbor lists.
        Args:
            fid: int frame id
        Returns:
            list[int] neighbor registered frame ids
        """
        if len(self.neighbors) == 0:
            raise ValueError("Neighbor lists need to be populated first")
        all_registered_ids = set(self.get_registered_frame_ids())

        return [nid for nid in self.neighbors[fid] if nid in all_registered_ids]

    # ---- projection dispatch helpers ----

    def _mask_out_borders(self, mask: np.ndarray, margin: int = 5) -> np.ndarray:
        """Equirect: zero top/bottom rows. Pinhole: zero all 4 sides."""
        if self.conf.projection == DepthProjection.EQUIRECTANGULAR:
            return mask_out_poles(mask, margin=margin)
        return mask_out_edges(mask, margin=margin)

    def read_depthmap(
        self, fid: int, use_registered_depthmap: bool
    ) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
        """
        Get the depth map for frame fid.
        Args:
            fid: int frame id
            use_registered_depthmap: bool whether to use the registered depth map or the predicted depth map
        Returns:
            tuple[FrameInfo, np.ndarray | None, np.ndarray | None]: tuple containing the frame info, the depth map and the mask for the frame or None if not found
        """

        fid_info = self.ci.get_frame_info(fid)

        if use_registered_depthmap:
            dmap_file = self.conf.dmap_folder / f"{fid_info['keyframe_name']}.npy"
        else:
            dmap_file = self.conf.ml_dmap_folder / f"{fid_info['keyframe_name']}.npy"

        if not dmap_file.exists():
            return fid_info, None, None
        dmap = np.load(dmap_file)

        h, w = dmap.shape
        dmap_mask = self.ci.get_keyframe_mask(fid, w, h)

        self._mask_out_borders(dmap_mask, margin=5)
        dmap[dmap_mask == 0] = 0
        return fid_info, dmap, dmap_mask

    def initialize_registration_with_sfm(self, fid: int) -> bool:
        """
        Initialize the registration of the predicted depth map wrt the colmap registered depth maps.
        Args:
            fid: int frame id
        Returns:
            bool: True if registered successfully, False otherwise
        """
        frame_info = self.ci.get_frame_info(fid)
        keyframe_name = frame_info["keyframe_name"]

        ml_dmap_file = self.conf.ml_dmap_folder / f"{keyframe_name}.npy"
        if not ml_dmap_file.exists():
            logger.warning("ML depth map not found: %s", ml_dmap_file)
            return False

        ml_depth_map = np.load(ml_dmap_file)
        h, w = ml_depth_map.shape
        depth_data.warn_dmap_shape_mismatch(self.conf.projection, frame_info, ml_depth_map.shape)

        img_mask = self.ci.get_keyframe_mask(fid, w, h)

        self._mask_out_borders(img_mask, margin=5)
        ml_depth_map[img_mask == 0] = 0

        reg_info = self.register_with_sfm(fid, ml_depth_map)
        if reg_info is None:
            logger.debug("Failed to register frame %d [%s] with SfM", fid, keyframe_name)
            return False

        self.store_sfm_candidate(fid, reg_info)

        return True

    def register_with_sfm(self, fid: int, pred_depth: np.ndarray) -> RegistrationInfo | None:
        """
        Register the predicted depth map using the SfM points and return the world points and the depth map.
        Args:
            fid: int frame id
            pred_depth: np.ndarray predicted depth map
        Returns:
            RegistrationInfo | None registration information or None if not enough inliers
        """

        h, w = pred_depth.shape

        # get pred depths for depth_samples
        sfm_depth_samples, _sfm_points = self.ci.get_frame_depth_samples(fid, self.conf.projection, w, h)

        sfm_depth_samples = np.array(sfm_depth_samples)

        mask = (sfm_depth_samples[:, 2] >= self.conf.dmin) & (sfm_depth_samples[:, 2] <= self.conf.dmax)
        sfm_depth_samples = sfm_depth_samples[mask]

        inlier_count_th = self.conf.registration_min_inlier_count
        if len(sfm_depth_samples) < inlier_count_th:
            logger.debug(
                "Not enough sfm depth samples for frame %d: %d < %d", fid, len(sfm_depth_samples), inlier_count_th
            )
            return None

        frame_info = self.ci.get_frame_info(fid)

        uv_samples = sfm_depth_samples[:, :2]
        picked_iu = uv_samples[..., 0].astype(int)
        picked_iv = uv_samples[..., 1].astype(int)
        pred_depth_samples = pred_depth[picked_iv, picked_iu]

        scale, shift, num_inliers = compute_robust_depth_scale_and_shift(
            pred_depth_samples,
            sfm_depth_samples[:, 2],
            conf=self.conf,
        )
        if num_inliers < inlier_count_th:
            logger.debug(
                "Not enough inliers for frame %d [%s]: %d/%d < %d",
                fid,
                frame_info["keyframe_path"].name,
                num_inliers,
                len(pred_depth_samples),
                inlier_count_th,
            )
            return None

        if abs(shift) > self.conf.registration_max_shift:
            logger.debug(
                "Shift is too large for frame %d [%s]: scale=%.4f shift=%.4f",
                fid,
                frame_info["keyframe_path"].name,
                scale,
                shift,
            )
            return None

        return RegistrationInfo(
            fid=fid,
            keyframe_name=frame_info["keyframe_name"],
            scale=scale,
            shift=shift,
            num_inliers=num_inliers,
            inlier_ratio=num_inliers / len(pred_depth_samples),
            method=RegistrationMethod.SFM,
            target_fid=None,
        )

    def register_wrt_a_depthmap(self, fid: int, target_fid: int) -> RegistrationInfo:
        """
        Register the predicted depth map for frame fid to the depth map for frame target_fid using dense registration.
        Args:
            fid: int frame id to register
            target_fid: int target frame id (needs to be registered)
        Returns:
            RegistrationInfo: registration information (num_inliers=0 and inlier_ratio=0.0 on failure)
        """

        fid_info, fid_dmap, fid_mask = self.read_depthmap(fid, use_registered_depthmap=False)

        fail_info = RegistrationInfo(
            fid=fid,
            keyframe_name=fid_info["keyframe_name"],
            scale=1.0,
            shift=0.0,
            num_inliers=0,
            inlier_ratio=0.0,
            method=RegistrationMethod.DEPTHMAP,
            target_fid=target_fid,
        )

        if fid_dmap is None or fid_mask is None:
            logger.warning("[Frame %d] No depth map found [%s]", fid, fid_info["keyframe_name"])
            return fail_info

        target_frame_info, target_dmap, _target_mask = self.read_depthmap(target_fid, use_registered_depthmap=True)
        if target_dmap is None:
            logger.warning(
                "[Frame %d] No target depth map found for frame %d [%s]",
                fid,
                target_fid,
                target_frame_info["keyframe_name"],
            )
            return fail_info

        # compute 3d points from the registered depth map and that project onto fid-frame
        nbr_points_to_register = self.conf.registration_dmap_sample_points

        target_points_world = utils.depth_map_to_world_points(target_frame_info, target_dmap, self.conf.projection)
        target_points_world = target_points_world[target_dmap > 0]
        if len(target_points_world) < nbr_points_to_register:
            logger.warning(
                "[Frame %d] Not enough target points to register to frame %d [%s]",
                fid,
                target_fid,
                target_frame_info["keyframe_name"],
            )
            return fail_info

        w = fid_dmap.shape[1]
        h = fid_dmap.shape[0]

        # convert the target points to uvd coordinates in the fid-frame
        uvd, valid_proj = depth_data.world_to_uvd(
            self.conf.projection, target_points_world.reshape(-1, 3), fid_info, w, h
        )

        # mask out the points that are outside the fid-frame or have invalid depth values
        valid_mask = (
            valid_proj
            & (uvd[:, 0] >= 1)
            & (uvd[:, 0] < w - 1)
            & (uvd[:, 1] >= 1)
            & (uvd[:, 1] < h - 1)
            & (uvd[:, 2] > 0)
        )
        uvd = uvd[valid_mask]
        if len(uvd) < nbr_points_to_register:
            logger.warning(
                "[Frame %d] Not enough valid points to register to frame %d [%s]",
                fid,
                target_fid,
                target_frame_info["keyframe_name"],
            )
            return fail_info

        # filter out points that are invalid in the fid-frame's depth map by checking uv coordinates in
        # the fid_mask
        valid_mask = fid_mask[uvd[:, 1].astype(int), uvd[:, 0].astype(int)] > 0
        uvd = uvd[valid_mask]
        if len(uvd) < nbr_points_to_register:
            logger.warning(
                "[Frame %d] Not enough valid points to register to frame %d [%s]",
                fid,
                target_fid,
                target_frame_info["keyframe_name"],
            )
            return fail_info

        # TODO: Should we prioritize the points that are closer to the fid-frame using the projected depth values?
        valid_mask = (uvd[:, 2] > self.conf.dmin) & (uvd[:, 2] < self.conf.dmax)
        uvd = uvd[valid_mask]
        if len(uvd) < nbr_points_to_register:
            logger.warning(
                "[Frame %d] Not enough valid points to register to frame %d [%s]",
                fid,
                target_fid,
                target_frame_info["keyframe_name"],
            )
            return fail_info

        # pick nbr_points_to_register random points from the valid points
        selected_points_indices = np.random.choice(len(uvd), size=nbr_points_to_register, replace=False)
        uvd = uvd[selected_points_indices]

        picked_iu = uvd[:, 0].astype(int)
        picked_iv = uvd[:, 1].astype(int)
        picked_target_depth = uvd[:, 2]

        fid_depth_samples = fid_dmap[picked_iv, picked_iu]

        scale, shift, num_inliers = compute_robust_depth_scale_and_shift(
            fid_depth_samples,
            picked_target_depth,
            conf=self.conf,
        )

        if abs(shift) > self.conf.registration_max_shift:
            logger.debug(
                "[Frame %d] Shift is too large for target frame %d: scale=%.4f shift=%.4f",
                fid,
                target_fid,
                scale,
                shift,
            )
            return fail_info

        return RegistrationInfo(
            fid=fid,
            keyframe_name=fid_info["keyframe_name"],
            scale=scale,
            shift=shift,
            num_inliers=num_inliers,
            inlier_ratio=num_inliers / len(fid_depth_samples),
            method=RegistrationMethod.DEPTHMAP,
            target_fid=target_fid,
        )

    def try_registering_depthmap_to_depthmaps(
        self,
        fid: int,
        candidate_registered_frame_ids: list[int],
        inlier_ratio_th: float = 0.8,
    ) -> bool:
        """
        Register the predicted depth map using the already registered depthmaps as a reference.
        Args:
            fid: int frame id to register
            candidate_registered_frame_ids: list[int] candidate registered frame ids. if empty, then finds them
            inlier_ratio_th: float inlier ratio threshold for dense registration, default [0.7]
        Returns:
            bool: True if registered successfully, False otherwise
        """

        if self.is_registered(fid):
            return False

        # if no candidate registered frame ids are provided, then find them
        if len(candidate_registered_frame_ids) == 0:
            candidate_registered_frame_ids = self.find_neighbor_registered_frame_ids(fid)

        if len(candidate_registered_frame_ids) == 0:
            logger.debug("[Frame %d] Could not find any candidate registered frames", fid)
            return False

        candidate_registered_frame_ids = candidate_registered_frame_ids[:10]

        # first check if we have any previous registration attempts and return the best one if it satisfies inlier_ratio_th
        best_reg_info = self.get_best_dmap_candidate(fid)
        if (
            best_reg_info is not None
            and best_reg_info.inlier_ratio > inlier_ratio_th
            and best_reg_info.target_fid is not None
        ):
            self.accept_dmap_registration(fid, best_reg_info.target_fid)
            return True

        for target_id in candidate_registered_frame_ids:
            reg_info = self.get_dmap_candidate(fid, target_id)
            if reg_info is None:
                reg_info = self.register_wrt_a_depthmap(fid, target_id)
                self.store_dmap_candidate(fid, reg_info)

            if reg_info.inlier_ratio > inlier_ratio_th:
                logger.debug("[Frame %d] Registered depthmap to frame %d", fid, target_id)
                self.accept_dmap_registration(fid, target_id)
                return True

        logger.debug("[Frame %d] Could not register depthmap to any of the candidate registered frames", fid)
        return False

    def _save_point_cloud(self, fid: int, use_registered_depthmap: bool = False, name_tag: str = "") -> None:
        """
        Save the registered cloud for a given frame id.
        Args:
            fid: int frame id
            use_registered_depthmap: bool whether to use the registered depth map or the predicted depth map
            name_tag: string name tag for the point cloud appended to the file name
        Returns:
            None
        """
        frame_info, dmap, dmap_mask = self.read_depthmap(fid, use_registered_depthmap)
        if dmap is None or dmap_mask is None:
            return

        validity_mask = dmap_mask > 0
        if validity_mask.sum() == 0:
            return

        height, width = dmap.shape
        out_pts = self.conf.out_pts
        out_pts.mkdir(parents=True, exist_ok=True)
        img = utils.load_image(frame_info["keyframe_path"], width, height)
        if img is None:
            return
        colors = img[validity_mask].reshape(-1, 3)
        points_world = utils.depth_map_to_world_points(frame_info, dmap, self.conf.projection)
        points = points_world[validity_mask].reshape(-1, 3)
        # points, colors = utils.filter_point_cloud(points, colors)
        file_name = f"{frame_info['keyframe_name']}"
        if name_tag != "":
            file_name += f"-{name_tag}"
        file_name += ".ply"
        utils.save_point_cloud(points, colors, None, out_pts / file_name)

    def save_registered_clouds(self) -> None:
        """
        Save the registered point clouds for all the registered frames.
        """
        if not self.conf.save_registered_points:
            return

        self._parallel_executor.run_in_parallel_no_return(
            self._save_point_cloud,
            item_list=self.ci.frame_ids(),
            progress_desc="Saving registered clouds",
            use_registered_depthmap=True,
            name_tag="registered",
        )

    def get_registered_depthmap(self, fid: int) -> tuple[dict, np.ndarray | None]:
        """
        Return the registered depth map for a given frame.
        Args:
            fid: int frame id
        """

        frame_info, ml_dmap, dmap_mask = self.read_depthmap(fid, use_registered_depthmap=False)
        if ml_dmap is None or dmap_mask is None:
            return frame_info, None

        reg_info = self.registration.get(fid, None)
        if reg_info is None:
            logger.warning("Frame %d does not have registration information but should have", fid)
            return frame_info, None

        depth_map = reg_info.scale * ml_dmap + reg_info.shift
        validity_mask = (depth_map > self.conf.dmin) & (depth_map < self.conf.dmax)
        validity_mask &= dmap_mask > 0
        if validity_mask.sum() == 0:
            logger.warning("No valid depth points for frame %d after applying scale/shift", fid)
            return frame_info, None

        # keep only points inside the scene axis-aligned bounding box
        if self.conf.filter_with_scene_box:
            idx = np.flatnonzero(validity_mask.ravel())
            pts = utils.depth_map_indices_to_world_points(frame_info, depth_map, self.conf.projection, idx)
            inside = self.ci.are_in_scene_bounding_box(pts)
            validity_mask = np.array(validity_mask, dtype=bool, copy=True)
            validity_mask.ravel()[idx] &= inside
            if validity_mask.sum() == 0:
                logger.warning(
                    "No valid depth points for frame %d inside scene bounding box",
                    fid,
                )
                return frame_info, None

        depth_map[~validity_mask] = 0

        return frame_info, depth_map

    def _last_resort_registration(
        self,
        inlier_ratio_th: float,
    ) -> None:
        """Register any remaining unregistered depthmaps to their nearest registered neighbour.

        This is a last-resort pass run at the end of every registration method.  It relaxes the
        inlier-ratio threshold and does not restrict the candidate pool, so it can pick
        up frames that failed the method-specific passes.

        Args:
            inlier_ratio_th:
        """
        unregistered_frame_ids = self.check_state()
        if len(unregistered_frame_ids) == 0:
            return

        logger.info("Remaining Frame Count: %d", len(unregistered_frame_ids))

        self._parallel_executor.run_in_parallel_no_return(
            self.try_registering_depthmap_to_depthmaps,
            item_list=unregistered_frame_ids,
            progress_desc="Registering depthmaps to registered depthmaps [last resort]",
            candidate_registered_frame_ids=[],
            inlier_ratio_th=inlier_ratio_th,
        )

        num_frames = len(self.ci.frame_ids())
        num_registered_frames = len(self.get_registered_frame_ids())

        logger.info("Registered %d/%d", num_registered_frames, num_frames)

    def run_via_sfm(self) -> None:
        """
        Register the predicted depth maps using the SfM points.

        Algorithm: Register each frame wrt the colmap first and run depthmap-to-depthmap registration
        only for unregistered frames.
        """

        logger.info("Registering depth maps via SfM method")

        self._parallel_executor.run_in_parallel_no_return(
            self.initialize_registration_with_sfm,
            item_list=self.ci.frame_ids(),
            progress_desc="Registering depthmaps to colmap [init]",
        )

        sfm_candidate_frame_ids = self.get_sfm_candidate_frame_ids()
        self._parallel_executor.run_in_parallel_no_return(
            self.accept_sfm_registration,
            item_list=sfm_candidate_frame_ids,
            progress_desc="Accepting SfM candidates",
        )
        logger.info("Accepted %d/%d SfM candidates", len(self.get_sfm_candidate_frame_ids()), len(self.ci.frame_ids()))

        unregistered_frame_ids = self.check_state()
        if len(unregistered_frame_ids) == 0:
            return

        # populate the candidate registered frame ids for each unregistered frame before running registration
        # so that we first try to register them wrt colmap registered depthmaps (instead of previously dmap registered ones)
        candidate_registered_frame_ids = {}
        for fid in unregistered_frame_ids:
            candidate_registered_frame_ids[fid] = self.find_neighbor_registered_frame_ids(fid)

        with ProgressLogger(
            len(unregistered_frame_ids),
            every_n=10,
            desc="Registering depthmaps to registered depthmaps",
            logger=logger,
        ) as progress:
            for fid in unregistered_frame_ids:
                self.try_registering_depthmap_to_depthmaps(
                    fid, candidate_registered_frame_ids[fid], inlier_ratio_th=0.8
                )
                progress.update()

        self._last_resort_registration(0.6)

    def run_via_relaxation(self) -> None:
        """
        Register the predicted depth maps using the relaxation method.
        """
        logger.info("Registering depth maps via relaxation method")

        self._parallel_executor.run_in_parallel_no_return(
            self.initialize_registration_with_sfm,
            item_list=self.ci.frame_ids(),
            progress_desc="Initializing registration state [with sfm]",
        )

        # sort the SfM candidate frame ids by inlier count (best candidates first)
        sfm_initialized_frame_ids = self.get_sfm_candidate_frame_ids()
        sfm_initialized_frame_ids.sort(key=lambda x: self.candidate_sfm_registrations[x].num_inliers, reverse=True)

        shift_priority = 0.15

        for it in range(3):
            # get the best 20% of the sfm-initialized but unregistered frame ids as seed frames
            seed_frame_ids = sfm_initialized_frame_ids[: int(len(sfm_initialized_frame_ids) * 0.34 * (it + 1))]
            logger.info("Selected %d seed frames for iteration %d/3", len(seed_frame_ids), it)
            if len(seed_frame_ids) == 0:
                break
            with ProgressLogger(
                len(seed_frame_ids),
                every_n=10,
                desc=f"Registering seed frames [relaxation] (iteration {it}/5)",
                logger=logger,
            ) as progress:
                for fid in seed_frame_ids:
                    if self.is_registered(fid):
                        progress.update()
                        continue
                    sfm_reg_info = self.get_sfm_candidate(fid)
                    if sfm_reg_info is None or sfm_reg_info.shift > shift_priority:
                        progress.update()
                        continue
                    self.accept_sfm_registration(fid)
                    progress.update()

            unregistered_frame_ids = self.check_state()
            if len(unregistered_frame_ids) == 0:
                return

            self._parallel_executor.run_in_parallel_no_return(
                self.try_registering_depthmap_to_depthmaps,
                item_list=unregistered_frame_ids,
                progress_desc=f"Registering neighbor frames around seed frames [relaxation] (iteration {it}/3) (first pass)",
                candidate_registered_frame_ids=[],
                inlier_ratio_th=0.8,
            )

            unregistered_frame_ids = self.check_state()
            if len(unregistered_frame_ids) == 0:
                return

            self._parallel_executor.run_in_parallel_no_return(
                self.try_registering_depthmap_to_depthmaps,
                item_list=unregistered_frame_ids,
                progress_desc=f"Registering neighbor frames around seed frames [relaxation] (iteration {it}/3) (second pass)",
                candidate_registered_frame_ids=[],
                inlier_ratio_th=0.7,
            )

        self._last_resort_registration(0.5)

        # enable more sfm-registered frames relaxing shift priority
        for it in range(2):
            enabled = 0
            shift_priority *= 2
            for fid in sfm_initialized_frame_ids:
                if self.is_registered(fid):
                    continue
                sfm_reg_info = self.get_sfm_candidate(fid)
                if sfm_reg_info is None or sfm_reg_info.shift > shift_priority:
                    continue
                self.accept_sfm_registration(fid)
                enabled += 1
            if enabled == 0:
                break

            unregistered_frame_ids = self.check_state()
            if len(unregistered_frame_ids) == 0:
                break

            self._parallel_executor.run_in_parallel_no_return(
                self.try_registering_depthmap_to_depthmaps,
                item_list=unregistered_frame_ids,
                progress_desc="Registering neighbor frames around seed frames (shift pass)",
                candidate_registered_frame_ids=[],
                inlier_ratio_th=0.8,
            )
            self._parallel_executor.run_in_parallel_no_return(
                self.try_registering_depthmap_to_depthmaps,
                item_list=unregistered_frame_ids,
                progress_desc="Registering neighbor frames around seed frames (shift pass)",
                candidate_registered_frame_ids=[],
                inlier_ratio_th=0.7,
            )

        self._last_resort_registration(0.25)


def register_ml_depthmaps(conf: RegistrationConf) -> None:
    """
    Register the predicted depth maps using requested method.
    Args:
        conf: RegistrationConf containing configuration
    Returns:
        None
    """

    logger.setLevel(conf.log_level)

    # convert thresholds given in metric_scale to colmap (not necessarily metric)'s scale
    if not np.isfinite(conf.metric_scale) or conf.metric_scale <= 0.0:
        raise ValueError(f"conf.metric_scale must be a finite positive value, got {conf.metric_scale!r}")
    conf.dmin = conf.dmin / conf.metric_scale
    conf.dmax = conf.dmax / conf.metric_scale
    conf.registration_max_shift = conf.registration_max_shift / conf.metric_scale
    conf.metric_scale = 1.0

    registration = Registration(conf)

    if conf.method == RegistrationPipeline.SFM:
        registration.run_via_sfm()
    elif conf.method == RegistrationPipeline.RELAXATION:
        registration.run_via_relaxation()
    else:
        raise ValueError(f"Invalid registration method: {conf.method}")

    # report the final state
    registration.save()
    registration.save_registered_clouds()


def mask_out_edges(mask: np.ndarray, margin: int = 3) -> np.ndarray:
    """
    Mask out the edges of the mask by setting the edges to 0.
    Args:
        mask: (H, W) mask
        margin: margin width
    """
    mask[0:margin, :] = 0
    mask[-margin:, :] = 0
    mask[:, 0:margin] = 0
    mask[:, -margin:] = 0
    return mask


def mask_out_poles(mask: np.ndarray, margin: int = 3) -> np.ndarray:
    """
    Mask out the edges of the mask by setting the edges to 0.
    Args:
        mask: (H, W) mask
        margin: margin width
    """
    mask[0:margin, :] = 0
    mask[-margin:, :] = 0
    return mask


def compute_depth_scale_and_shift(src_depth_samples: np.ndarray, dst_depth_samples: np.ndarray) -> tuple[float, float]:
    """
    Compute scale and shift from source depth samples to destination depth samples. The transform maps src_depth_samples
    to dst_depth_samples: dst_depth_samples = scale * src_depth_samples + shift

    Args:
        src_depth_samples: Nx1 array of source depth samples
        dst_depth_samples: Nx1 array of destination depth samples
    Returns:
        scale: float
        shift: float
    """

    if len(src_depth_samples) != len(dst_depth_samples):
        raise ValueError("Source and destination depth samples must have the same length")
    if len(src_depth_samples) < 3 or len(dst_depth_samples) < 3:
        raise ValueError("Need at least 3 points to compute scale and shift transform")

    # Compute centroids
    src_centroid = np.mean(src_depth_samples)
    dst_centroid = np.mean(dst_depth_samples)

    # Center the depth samples
    src_centered = src_depth_samples - src_centroid
    dst_centered = dst_depth_samples - dst_centroid
    src_centered = src_centered.reshape(-1, 1)
    dst_centered = dst_centered.reshape(-1, 1)

    # Compute scale
    scale = np.sqrt(np.mean(dst_centered**2, axis=0)) / np.sqrt(np.mean(src_centered**2, axis=0))[0]

    # Compute translation
    shift = dst_centroid - scale * src_centroid

    return float(scale[0]), float(shift[0])


def compute_robust_depth_scale_and_shift_fallback(
    src_depth_samples: np.ndarray,
    dst_depth_samples: np.ndarray,
    trim_ratio: float = 0.1,
) -> tuple[float, float, int]:
    """Fallback method for robust scale and shift estimation.

    dst_depth_samples = scale * src_depth_samples + shift

    The method:
    1) Estimate per-sample scale and shift using median-centered samples.
    2) Sort scales and shifts, trim outliers.
    3) Compute a single robust scale and shift from inliers.

    Args:
        src_depth_samples: Nx1 array of source depth samples
        dst_depth_samples: Nx1 array of destination depth samples
        trim_ratio: ratio of outliers to trim
    Returns:
        scale: float
        shift: float
        inliers: int
    """
    N = len(src_depth_samples)
    if N != len(dst_depth_samples):
        raise ValueError("Source and destination depth samples must have the same length")
    if N < 3:
        raise ValueError("Need at least 3 points to compute scale and shift transform")

    # Check for NaN/Inf in inputs
    valid_mask = np.isfinite(src_depth_samples) & np.isfinite(dst_depth_samples)
    if not valid_mask.all():
        logger.warning("Depth samples contain NaN/Inf values; filtering invalid samples for robust estimation")
    src = src_depth_samples[valid_mask].astype(np.float64)
    dst = dst_depth_samples[valid_mask].astype(np.float64)
    if len(src) < 3:
        return 1.0, 0.0, 0

    # Median-center to get per-sample scale/shift estimates.
    src_med = np.median(src)
    dst_med = np.median(dst)
    src_delta = src - src_med
    dst_delta = dst - dst_med

    # Avoid division by tiny deltas.
    delta_mask = np.abs(src_delta) > 1e-6
    src_valid = src[delta_mask]
    dst_valid = dst[delta_mask]
    if len(src_valid) < 3:
        return 1.0, 0.0, 0

    scale_candidates = dst_delta[delta_mask] / src_delta[delta_mask]
    shift_candidates = dst_valid - scale_candidates * src_valid

    # Sort scales and shifts and trim outliers.
    scales_sorted = np.sort(scale_candidates)
    shifts_sorted = np.sort(shift_candidates)
    lower_idx = int(trim_ratio * (len(scales_sorted) - 1))
    upper_idx = int((1.0 - trim_ratio) * (len(scales_sorted) - 1))
    scale_low, scale_high = scales_sorted[lower_idx], scales_sorted[upper_idx]
    shift_low, shift_high = shifts_sorted[lower_idx], shifts_sorted[upper_idx]

    inlier_mask = (
        (scale_candidates >= scale_low)
        & (scale_candidates <= scale_high)
        & (shift_candidates >= shift_low)
        & (shift_candidates <= shift_high)
    )
    if np.sum(inlier_mask) < 3:
        # Fall back to median-based estimates if trimming is too aggressive.
        robust_scale = float(np.median(scale_candidates))
        robust_shift = float(np.median(dst_valid - robust_scale * src_valid))
        return robust_scale, robust_shift, int(len(scale_candidates))

    src_inliers = src_valid[inlier_mask]
    dst_inliers = dst_valid[inlier_mask]

    # Robust final estimates: median scale then median shift on inliers.
    robust_scale = float(np.median(scale_candidates[inlier_mask]))
    robust_shift = float(np.median(dst_inliers - robust_scale * src_inliers))
    return robust_scale, robust_shift, int(np.sum(inlier_mask))


def compute_robust_depth_scale_and_shift(
    src_depth_samples: np.ndarray,
    dst_depth_samples: np.ndarray,
    conf: RegistrationConf,
) -> tuple[float, float, int]:
    """
    Compute robust scale and shift from source depth samples to destination depth samples.
    Args:
        src_depth_samples: Nx1 array of source depth samples
        dst_depth_samples: Nx1 array of destination depth samples
        conf: RegistrationConf containing registration parameters
    Returns:
        scale: float
        shift: float
        inliers: int
    """

    max_iterations = conf.registration_max_iters
    inlier_threshold = conf.registration_inlier_th
    early_exit_ratio = conf.registration_early_exit
    inlier_count_th = conf.registration_min_inlier_count
    shift_th = conf.registration_max_shift

    N = len(src_depth_samples)
    if N != len(dst_depth_samples):
        raise ValueError(
            f"⚠️ Source and destination depth samples must have the same length: {N} != {len(dst_depth_samples)}"
        )
    if N < inlier_count_th:
        raise ValueError(f"⚠️ Need at least {inlier_count_th} points to compute scale and shift transform")

    # Filter invalid/degenerate samples up front.
    finite_mask = np.isfinite(src_depth_samples) & np.isfinite(dst_depth_samples)
    if not finite_mask.all():
        logger.debug("Depth samples contain NaN/Inf values; filtering invalid samples")
    src_depth_samples = src_depth_samples[finite_mask]
    dst_depth_samples = dst_depth_samples[finite_mask]

    positive_mask = (src_depth_samples > 1e-6) & (dst_depth_samples > 1e-6)
    if not positive_mask.all():
        logger.debug("Depth samples contain non-positive values; filtering invalid samples")
    src_depth_samples = src_depth_samples[positive_mask]
    dst_depth_samples = dst_depth_samples[positive_mask]

    N = len(src_depth_samples)
    if N < inlier_count_th:
        return 1.0, 0.0, 0

    best_inliers = 0
    best_scale = 1.0
    best_shift = 0.0

    inlier_set: list[int] = []

    # RANSAC loop
    min_src_std = 1e-6
    for iteration in range(max_iterations):
        if len(inlier_set) > 0.1 * N and iteration < 100:
            sample_indices = np.random.choice(inlier_set, size=3, replace=False)
        else:
            sample_indices = np.random.choice(N, size=3, replace=False)

        src_sample = src_depth_samples[sample_indices]
        dst_sample = dst_depth_samples[sample_indices]
        if np.std(src_sample) < min_src_std:
            continue

        # Compute scale and shift from sample
        scale, shift = compute_depth_scale_and_shift(src_sample, dst_sample)
        if abs(shift) > shift_th:
            continue

        # Transform all source depth samples
        transformed_depth_samples = scale * src_depth_samples + shift

        # compute the error in terms of abs percentage change wrt destination depth samples
        denom = np.maximum(np.abs(dst_depth_samples), 1e-3)
        error = np.abs(transformed_depth_samples - dst_depth_samples) / denom
        inliers = error < inlier_threshold
        num_inliers = np.sum(inliers)
        if num_inliers <= 3:
            continue

        # Update best model if this is better
        if num_inliers > best_inliers:
            best_inliers = num_inliers
            best_scale, best_shift = scale, shift
            inlier_set = [k for k in range(N) if inliers[k]]

            # Refine using all inliers
            best_scale, best_shift = compute_depth_scale_and_shift(
                src_depth_samples[inliers], dst_depth_samples[inliers]
            )
            transformed_depth_samples = best_scale * src_depth_samples + best_shift
            denom = np.maximum(np.abs(dst_depth_samples), 1e-3)
            error = np.abs(transformed_depth_samples - dst_depth_samples) / denom
            inliers = error < inlier_threshold
            num_inliers = np.sum(inliers)
            best_inliers = num_inliers
            inlier_set = [k for k in range(N) if inliers[k]]

        if best_inliers > early_exit_ratio * N:
            break

    if best_inliers < inlier_count_th or not np.isfinite(best_scale) or not np.isfinite(best_shift):
        fallback_scale, fallback_shift, fallback_inliers = compute_robust_depth_scale_and_shift_fallback(
            src_depth_samples, dst_depth_samples
        )
        return fallback_scale, fallback_shift, fallback_inliers

    return best_scale, best_shift, best_inliers


def apply_transform(src_pts: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """
    Apply a similarity transform to a point cloud.
    The similarity transform maps src_pts to dst_pts: dst_pts = s*R*src_pts + t
    Args:
        src_pts: (N, 3) array of source points
        transform: (4, 4) similarity transformation matrix. Apply this transformation to src_pts to get dst_pts.
    Returns:
        dst_pts: (N, 3) array of destination points
    """
    if len(src_pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # Check for invalid input points
    if not np.isfinite(src_pts).all():
        logger.warning("Input points contain NaN/Inf values")
        valid_mask = np.isfinite(src_pts).all(axis=1)
        logger.warning("  %d invalid points out of %d", (~valid_mask).sum(), len(src_pts))

    # Check for invalid transform
    if not np.isfinite(transform).all():
        logger.error("Transform matrix contains NaN/Inf values")
        logger.error("Transform:\n%s", transform)
        raise ValueError("Invalid transform matrix")

    src_pts_homo = np.hstack([src_pts, np.ones((len(src_pts), 1))])
    dst_pts_homo = (transform @ src_pts_homo.T).T
    dst_pts = dst_pts_homo[:, :3].copy()

    # Check output for issues
    if not np.isfinite(dst_pts).all():
        logger.warning("Transformed points contain NaN/Inf values")
        valid_mask = np.isfinite(dst_pts).all(axis=1)
        logger.warning("  %d invalid points out of %d", (~valid_mask).sum(), len(dst_pts))

    return np.asarray(dst_pts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", type=Path, help="Path to the dataset folder")
    parser.add_argument(
        "--image_folder",
        "-i",
        type=Path,
        default="images",
        help="Path to the image folder relative to dataset. default [keyframes]",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default="./", help="Path to the output folder relative to dataset. default [./]"
    )
    parser.add_argument(
        "--colmap_folder",
        "-c",
        type=Path,
        default="sparse",
        help="Path to the colmap folder relative to dataset, default [sparse]",
    )
    parser.add_argument("--dmin", type=float, default=0.1, help="Minimum depth, default [0.1] (meters)")
    parser.add_argument("--dmax", type=float, default=10.0, help="Maximum depth, default [10.0] (meters)")
    parser.add_argument(
        "--save_registered_points", "-r", action="store_true", help="Save registered points (default: False)"
    )
    parser.add_argument(
        "--max_workers", "-w", type=int, default=2, help="Number of max workers in parallel (default: 2)"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output (default: False)")
    parser.add_argument(
        "--filter_with_scene_box",
        dest="filter_with_scene_box",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Filter depth pixels by scene axis-aligned bounding box (default: True). "
            "Use --no-filter-with-scene-box or --no-filter_with_scene_box to disable."
        ),
    )
    parser.add_argument(
        "--scene_box_nb_neighbors",
        type=int,
        default=20,
        help="Number of neighbors for scene axis-aligned bounding box (default: 20)",
    )
    parser.add_argument(
        "--scene_box_outlier_std_ratio",
        type=float,
        default=2.0,
        help="Outlier std ratio for scene axis-aligned bounding box (default: 2.0)",
    )
    parser.add_argument(
        "--metric_scale",
        type=float,
        default=1.0,
        help="Used to scale given metric registration thresholds to colmap (not necessarily metric) units. Default: 1.0.",
    )
    parser.add_argument("--n_min_tracks", type=int, default=3, help="Minimum number of tracks for SfM (default: 3)")
    parser.add_argument(
        "--projection",
        choices=[p.value for p in DepthProjection],
        default=DepthProjection.PINHOLE.value,
        help="Camera projection model for the depth maps (default: equirectangular)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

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

    conf = RegistrationConf(
        dataset=args.dataset,
        image_folder=image_folder,
        colmap_folder=colmap_folder,
        out_folder=output_folder,
        dmap_folder=output_folder / "dmaps",
        ml_dmap_folder=output_folder / "ml_dmaps",
        out_pts=output_folder / "pts",
        segmentation_folder=segmentation_folder,
        mask_folder=mask_folder,
        ignore_mask_ids=ignore_mask_ids,
        metric_scale=args.metric_scale,
        dmin=args.dmin,
        dmax=args.dmax,
        filter_with_scene_box=args.filter_with_scene_box,
        scene_box_nb_neighbors=args.scene_box_nb_neighbors,
        scene_box_outlier_std_ratio=args.scene_box_outlier_std_ratio,
        n_min_tracks=args.n_min_tracks,
        save_registered_points=args.save_registered_points,
        max_workers=args.max_workers,
        verbose=args.verbose,
        method=RegistrationPipeline.SFM,
        projection=DepthProjection(args.projection),
        log_level=logging.INFO,
    )
    if not conf.ml_dmap_folder.exists():
        raise FileNotFoundError(f"ML depth map folder not found: {conf.ml_dmap_folder}")

    register_ml_depthmaps(conf)
