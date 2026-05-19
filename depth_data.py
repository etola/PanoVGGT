"""Per-frame depth-map state, LRU cache, and projection-aware dispatch helpers.

The classes ``DepthData`` and ``DepthDataCache`` carry per-frame state and an
on-disk-backed LRU cache.  The module-level helpers (``frame_pose``,
``world_to_uvd``, ``dmap_pixel_rays``, ``cam_to_dmap_depth``,
``warn_dmap_shape_mismatch``) implement the projection-aware dispatch shared by
users like ``fuse_depthmaps`` and ``register_to_colmap``.
"""

import logging
import pickle
import threading
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np

if TYPE_CHECKING:
    from . import colmap_interface as colmap_interface
    from . import utils as utils
else:
    try:
        from . import colmap_interface
        from . import utils
    except ImportError:  # Allow running modules as scripts without package context.
        import colmap_interface
        import utils


DepthProjection = colmap_interface.DepthProjection

logger = logging.getLogger(__name__)


class DepthData:
    def __init__(self, frame_info: dict[str, Any]) -> None:
        self.fid: int = int(frame_info["frame_id"])
        self.img_path: Path = frame_info["keyframe_path"]
        self.dmap: np.ndarray | None = None
        self.nmap: np.ndarray | None = None  # normal map for the depth map
        self.img: np.ndarray | None = None
        self.plane_id_map: np.ndarray | None = None
        self.planes: list[np.ndarray] | None = None
        self.plane_sfm_point_ids: dict[int, np.ndarray] | None = None
        self.segmentation_mask: np.ndarray | None = None
        self.merged_dmap: np.ndarray | None = None
        self.valid_mask: np.ndarray | None = None
        self.exported_mask: np.ndarray | None = None
        self.neighbor_frame_ids: list[int] = []
        self.valid_layers: dict[int, np.ndarray] = {}  # key: neighbor_fid, value: validity_mask for that neighbor frame

    def set(
        self,
        dmap: np.ndarray,
        nmap: np.ndarray | None,
        segmentation_mask: np.ndarray | None,
        neighbor_frame_ids: list[int],
    ) -> None:
        self.dmap = dmap
        self.nmap = nmap
        self.img = utils.load_image(self.img_path, dmap.shape[1], dmap.shape[0])
        self.exported_mask = np.zeros((dmap.shape[0], dmap.shape[1]), dtype=bool)
        self.segmentation_mask = segmentation_mask
        self.neighbor_frame_ids = neighbor_frame_ids
        self.valid_layers = {}  # key: neighbor_fid, value: validity_mask for that neighbor frame

    @staticmethod
    def purge_depthdata_markers(folder: Path, fid: int) -> None:
        """Remove sidecar files tied to default depthdata so a corrupt pickle can be rebuilt."""
        for name in (f"{fid}_validation_completed", f"{fid}_plane_completed"):
            p = folder / name
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def image_name(self) -> str:
        return self.img_path.name.split(".")[0]

    def h(self) -> int:
        if self.dmap is None:
            raise ValueError("Depth map is not loaded")
        return int(self.dmap.shape[0])

    def w(self) -> int:
        if self.dmap is None:
            raise ValueError("Depth map is not loaded")
        return int(self.dmap.shape[1])

    def save(self, folder: Path, tag: str = "") -> None:  # save depthdata structure
        path = self.filename(folder, tag=tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self, f)
        tmp.replace(path)

    def load(self, folder: Path, tag: str = "") -> "DepthData":  # load depthdata structure
        path = self.filename(folder, tag=tag)
        try:
            with open(path, "rb") as f:
                return cast(DepthData, pickle.load(f))
        except (EOFError, pickle.UnpicklingError) as exc:
            logger.warning("Corrupt depthdata pickle, removing %s: %s", path, exc)
            try:
                path.unlink(missing_ok=True)
            except OSError as unlink_exc:
                logger.warning("Could not remove corrupt pickle %s: %s", path, unlink_exc)
            if not tag:
                DepthData.purge_depthdata_markers(folder, self.fid)
            raise FileNotFoundError(str(path)) from exc

    @staticmethod
    def load_by_fid(folder: Path, fid: int, tag: str = "") -> "DepthData":
        """Load DepthData from disk by frame id (no existing instance needed)."""
        name = f"{fid}-depthdata-{tag}.pkl" if tag else f"{fid}-depthdata.pkl"
        path = folder / name
        try:
            with open(path, "rb") as f:
                return cast(DepthData, pickle.load(f))
        except (EOFError, pickle.UnpicklingError) as exc:
            logger.warning("Corrupt depthdata pickle, removing %s: %s", path, exc)
            try:
                path.unlink(missing_ok=True)
            except OSError as unlink_exc:
                logger.warning("Could not remove corrupt pickle %s: %s", path, unlink_exc)
            if not tag:
                DepthData.purge_depthdata_markers(folder, fid)
            raise FileNotFoundError(str(path)) from exc

    def filename(self, folder: Path | None = None, tag: str = "") -> Path:
        name = f"{self.fid}-depthdata-{tag}.pkl" if tag else f"{self.fid}-depthdata.pkl"
        if folder is None:
            return Path(name)
        return folder / name


class DepthDataCache:
    """
    LRU cache for DepthData: keeps at most max_frames in memory (0 = unlimited).
    All frames are persisted to folder; loading and eviction go through this class.

    Frames returned by get() are "pinned" so they are not evicted while in use.
    Call unpin_thread() when a unit of work is done (e.g. after a parallel task
    returns, or at the end of a function that called get()). Pinning ensures
    results with a limited cache match the unlimited case.
    """

    def __init__(self, folder: Path, max_frames: int = 0) -> None:
        self._folder = folder
        self._max_frames = max_frames  # 0 = unlimited
        self._known_frame_ids: set[int] = set()
        self._known_frame_ids_order: list[int] = []  # insertion order for deterministic iteration
        self._cache: dict[int, DepthData] = {}
        self._cache_order: list[int] = []
        self._pinned_counts: dict[int, int] = {}
        self._lock = threading.Lock()
        self._thread_local = threading.local()

    def reset_max_frames(self, max_frames: int) -> None:
        """Reset the maximum number of frames in the cache."""
        with self._lock:
            self._max_frames = max_frames

    def _thread_pinned_fids(self) -> set[int]:
        """Return the current thread's set of pinned frame ids (create if needed)."""
        if not hasattr(self._thread_local, "fids"):
            self._thread_local.fids = set()
        return cast(set[int], self._thread_local.fids)

    def _pin_locked(self, fid: int) -> None:
        """Pin fid under lock, with per-thread de-dup to avoid double counting."""
        thread_fids = self._thread_pinned_fids()
        if fid in thread_fids:
            return
        thread_fids.add(fid)
        self._pinned_counts[fid] = self._pinned_counts.get(fid, 0) + 1

    def _unpin_locked(self, fid: int) -> None:
        """Unpin fid under lock, adjusting ref counts if this thread pinned it."""
        thread_fids = self._thread_pinned_fids()
        if fid not in thread_fids:
            return
        thread_fids.discard(fid)
        count = self._pinned_counts.get(fid, 0)
        if count <= 1:
            self._pinned_counts.pop(fid, None)
        else:
            self._pinned_counts[fid] = count - 1

    def _pin(self, fid: int) -> None:
        with self._lock:
            self._pin_locked(fid)

    def _unpin(self, fid: int) -> None:
        with self._lock:
            self._unpin_locked(fid)

    def unpin_thread(self) -> None:
        """Unpin all frames that were get()'d by the current thread. Call when a unit of work is done."""
        with self._lock:
            for fid in list(self._thread_pinned_fids()):
                self._unpin_locked(fid)
            self._thread_pinned_fids().clear()

    def unpin(self, fid: int) -> None:
        """Unpin a single frame for the current thread."""
        with self._lock:
            self._unpin_locked(fid)

    def clear_cache(self) -> None:
        """Flush all cached frames to disk and free the in-memory cache.

        The set of known frame ids is preserved so that subsequent get() calls
        can still load frames from disk.
        """
        with self._lock:
            for fid in self._cache:
                self._cache[fid].save(self._folder)
            self._cache.clear()
            self._cache_order.clear()
            self._pinned_counts.clear()
            # Ensure this thread's pin-tracking set is consistent with cleared counts.
            self._thread_pinned_fids().clear()

    def add(self, fid: int, dd: DepthData | None) -> None:
        """Persist DepthData to disk, register frame, and optionally keep in memory cache."""
        if dd is not None:
            dd.save(self._folder)
        if fid not in self._known_frame_ids:
            self._known_frame_ids.add(fid)
            self._known_frame_ids_order.append(fid)
        if dd is not None:
            with self._lock:
                if self._max_frames == 0 or len(self._cache) < self._max_frames:
                    if fid not in self._cache:
                        self._cache[fid] = dd
                        self._cache_order.append(fid)

    def get(self, fid: int) -> DepthData | None:
        """Return DepthData for frame, loading from disk if not in cache. Pins the frame; evicts only unpinned LRU when full."""
        if fid not in self._known_frame_ids:
            return None
        with self._lock:
            if fid in self._cache:
                self._cache_order.remove(fid)
                self._cache_order.append(fid)
                dd = self._cache[fid]
                self._pin_locked(fid)
                return dd
        dd = DepthData.load_by_fid(self._folder, fid)
        with self._lock:
            if fid in self._cache:
                self._cache_order.remove(fid)
                self._cache_order.append(fid)
                cached_dd = self._cache[fid]
                self._pin_locked(fid)
                return cached_dd
            tried = 0
            while self._max_frames > 0 and len(self._cache) >= self._max_frames and self._cache_order:
                victim_fid = self._cache_order.pop(0)
                if self._pinned_counts.get(victim_fid, 0) > 0:
                    self._cache_order.append(victim_fid)
                    tried += 1
                    if tried >= len(self._cache):
                        break
                else:
                    victim_dd = self._cache.pop(victim_fid)
                    victim_dd.save(self._folder)
                    tried = 0
            if self._max_frames > 0 and len(self._cache) >= self._max_frames:
                raise RuntimeError(
                    "DepthDataCache exhausted: max_frames=%d, every cached entry is pinned; "
                    "cannot load frame %d. Increase max_cache_frames or reduce parallel pin overlap."
                    % (self._max_frames, fid)
                )
            self._cache[fid] = dd
            self._cache_order.append(fid)
            self._pin_locked(fid)
            return dd

    def has_frame(self, fid: int) -> bool:
        """Return True if this frame has depth data (on disk or in cache)."""
        return fid in self._known_frame_ids

    def known_frame_ids(self) -> list[int]:
        """Return list of frame ids that have depth data (insertion order)."""
        return list(self._known_frame_ids_order)

    def save_frame(self, fid: int) -> None:
        """Persist frame's DepthData to disk (default filename)."""
        dd = self.get(fid)
        if dd is not None:
            dd.save(self._folder)
            self._unpin(fid)

    def save_frame_tagged(self, fid: int, tag: str) -> None:
        """Persist frame's DepthData to disk with a tag (e.g. 'refined')."""
        dd = self.get(fid)
        if dd is not None:
            dd.save(self._folder, tag=tag)
            self._unpin(fid)

    def print_cache_state(self) -> None:
        """
        Log cache statistics: registered frames, LRU size, pin refcounts, and (for this thread only)
        pinned frame ids.
        """
        with self._lock:
            n_known = len(self._known_frame_ids)
            n_cached = len(self._cache)
            max_f = self._max_frames
            n_pinned_fids = len(self._pinned_counts)
            total_pin_refs = sum(self._pinned_counts.values()) if self._pinned_counts else 0
            n_cached_with_pins = sum(1 for fid in self._cache if self._pinned_counts.get(fid, 0) > 0)

        tl_pinned = len(self._thread_pinned_fids())
        max_desc = str(max_f) if max_f > 0 else "unlimited"

        logger.info(
            "DepthDataCache: known_frames=%d in_memory_cached=%d max_in_memory=%s "
            "distinct_pinned_frame_ids=%d total_pin_refcount=%d cached_entries_with_pins=%d "
            "cached_entries_unpinned=%d [calling_thread] thread_pinned_fids=%d",
            n_known,
            n_cached,
            max_desc,
            n_pinned_fids,
            total_pin_refs,
            n_cached_with_pins,
            n_cached - n_cached_with_pins,
            tl_pinned,
        )


# ---- projection dispatch helpers ----


def _sole_pinhole_image_info(frame_info: dict[str, Any]) -> dict[str, Any]:
    """Return the sole image_info entry; raises if pinhole frame has != 1 image."""
    infos = frame_info.get("image_infos")
    if not isinstance(infos, dict) or len(infos) != 1:
        raise ValueError("pinhole projection requires frame_info['image_infos'] to contain exactly one entry")
    return cast(dict[str, Any], next(iter(infos.values())))


def frame_pose(projection: DepthProjection, frame_info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(R, t, c)`` for the projection's reference frame.

    Equirect uses the rig pose from ``frame_info``; pinhole uses the sole
    ``image_info`` pose. ``c`` is the camera center in world coordinates.
    """
    if projection == DepthProjection.EQUIRECTANGULAR:
        R = np.asarray(frame_info["R"], dtype=np.float64)
        t = np.asarray(frame_info["t"], dtype=np.float64)
        c = np.asarray(frame_info["c"], dtype=np.float64)
        return R, t, c
    img = _sole_pinhole_image_info(frame_info)
    R = np.asarray(img["R"], dtype=np.float64)
    t = np.asarray(img["t"], dtype=np.float64)
    c = -R.T @ t
    return R, t, c


def world_to_uvd(
    projection: DepthProjection,
    world_points: np.ndarray,
    frame_info: dict[str, Any],
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points to ``(uvd, valid_mask)``.

    ``valid_mask`` filters NaN rows for pinhole points behind the image plane.
    """
    if projection == DepthProjection.EQUIRECTANGULAR:
        uvd = utils.world_points_to_uvd_in_spherical(world_points, frame_info, w)
        valid = np.isfinite(uvd[:, 2])
    else:
        uvd = utils.world_points_to_uvd_in_pinhole(world_points, frame_info, (w, h))
        valid = np.isfinite(uvd[:, 0]) & np.isfinite(uvd[:, 1]) & np.isfinite(uvd[:, 2])
    return uvd, valid


def dmap_pixel_rays(
    projection: DepthProjection,
    frame_info: dict[str, Any],
    w: int,
    h: int,
    *,
    flat_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Per-pixel cam-frame ray with ``d=1``.

    Equirect rays are unit length. Pinhole rays have ``z = 1`` (so
    ``lambda * dir`` gives a cam-frame point with z-depth ``lambda``).
    """
    if flat_idx is None:
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        uvd = np.stack([uu.ravel(), vv.ravel(), np.ones(w * h, dtype=np.float64)], axis=1)
    else:
        idx = np.asarray(flat_idx, dtype=np.intp)
        u = (idx % w).astype(np.float64)
        v = (idx // w).astype(np.float64)
        uvd = np.column_stack([u, v, np.ones(idx.size, dtype=np.float64)])
    if projection == DepthProjection.EQUIRECTANGULAR:
        return colmap_interface.spherical_uvd_to_ray_in_cam(uvd, (w, h))
    img = _sole_pinhole_image_info(frame_info)
    K = np.asarray(img["K"], dtype=np.float64)
    calib_w, calib_h = int(img["width"]), int(img["height"])
    if (w, h) != (calib_w, calib_h):
        sx, sy = w / float(calib_w), h / float(calib_h)
        S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        K = S @ K
    return colmap_interface.perspective_uvd_to_ray_in_cam(uvd, K)


def cam_to_dmap_depth(projection: DepthProjection, cam_pts: np.ndarray) -> np.ndarray:
    """Convert cam-frame points to the depth value stored in ``dmap``.

    Equirect dmap stores radial distance ``||cam_pt||``; pinhole dmap stores ``cam_pt.z``.
    """
    cam = np.asarray(cam_pts)
    if projection == DepthProjection.EQUIRECTANGULAR:
        return cast(np.ndarray, np.linalg.norm(cam, axis=1))
    return cast(np.ndarray, cam[:, 2])


def warn_dmap_shape_mismatch(
    projection: DepthProjection,
    frame_info: dict[str, Any],
    shape: tuple[int, ...],
) -> None:
    """Warn (do not fail) if dmap shape disagrees with the projection's expectation.

    Uses ``frame_info["frame_id"]`` and ``frame_info["keyframe_name"]`` for log context.
    """
    if len(shape) < 2:
        return
    fid = int(frame_info.get("frame_id", -1))
    keyframe = frame_info.get("keyframe_name", "?")
    h, w = int(shape[0]), int(shape[1])
    if projection == DepthProjection.EQUIRECTANGULAR:
        if w != 2 * h:
            logger.warning(
                "Frame %d [%s]: equirect dmap shape (%d, %d) violates w == 2*h",
                fid,
                keyframe,
                h,
                w,
            )
        return
    infos = frame_info.get("image_infos")
    if not isinstance(infos, dict) or len(infos) != 1:
        logger.warning(
            "Frame %d [%s]: pinhole projection expects exactly one image_info, got %s",
            fid,
            keyframe,
            len(infos) if isinstance(infos, dict) else type(infos).__name__,
        )
        return
    img = next(iter(infos.values()))
    calib_w = int(img["width"])
    calib_h = int(img["height"])
    if calib_w <= 0 or calib_h <= 0:
        return
    dmap_aspect = w / float(h)
    calib_aspect = calib_w / float(calib_h)
    if abs(dmap_aspect - calib_aspect) / max(calib_aspect, 1e-6) > 0.01:
        logger.warning(
            "Frame %d [%s]: pinhole dmap aspect %.4f (%dx%d) differs from calibration aspect %.4f (%dx%d) by >1%%",
            fid,
            keyframe,
            dmap_aspect,
            w,
            h,
            calib_aspect,
            calib_w,
            calib_h,
        )
