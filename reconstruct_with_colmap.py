#!/usr/bin/env python3
"""
PanoVGGT batch reconstruction anchored to a COLMAP reconstruction.

For every contiguous (non-overlapping) batch of N frames from a COLMAP model:
  1. Run PanoVGGT on each frame's equirect panorama (keyframe).
  2. Filter the per-batch point cloud (filters 1+2+4+5 [+6]).
  3. Estimate a per-batch Sim(3) via Umeyama on
     PanoVGGT predicted camera centers → COLMAP camera centers.
  4. Transform the filtered cloud into COLMAP's world frame and save.

At the end, merge all transformed batches into a single PLY, plus a camera
frustum trajectory for visual QA.

See PLAN.md for the design write-up.

Example:
  python reconstruct_with_colmap.py \\
    --workfolder /path/to/dataset \\
    --colmap-folder sparse \\
    --panorama-folder keyframes \\
    --image-folder images_cubemap \\
    --output outputs/colmap_run1 \\
    --batch-size 20 \\
    --filter --filter-consensus
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import open3d as o3d
import torch
from PIL import Image
from torchvision import transforms

# Reused from infer.py
from infer import (
    _TARGET_H, _TARGET_W,
    load_model, forward_pass, _apply_filters,
)

# Reused from panovggt utilities (frustum mesh for trajectory PLY)
from panovggt.utils.basic import _camera_frustum_mesh

# colmap_interface and ColmapInterface are imported lazily inside main() so this
# module's helpers (umeyama_sim3, apply_sim3, …) remain importable even if the
# colmap_interface dependency chain (pycolmap, progress_logger, …) is incomplete.


# =========================================================================
#  1.  Sim(3) helpers
# =========================================================================

def umeyama_sim3(src: np.ndarray, dst: np.ndarray,
                 with_scale: bool = True):
    """Closed-form Sim(3) that maps src → dst (Umeyama 1991).

    Args:
        src, dst : (N, 3) corresponding 3D points.
        with_scale : if False, force s=1 (rigid alignment).

    Returns:
        (s, R, t, rmse, residuals):
            s         : float scale
            R         : (3, 3) rotation, reflection-free
            t         : (3,)  translation
            rmse      : root-mean-square residual ‖dst - (s R src + t)‖
            residuals : (N,)  per-point residuals
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"umeyama_sim3: incompatible shapes {src.shape} vs {dst.shape}")
    N = src.shape[0]
    if N < 2:
        raise ValueError(f"umeyama_sim3 needs ≥2 correspondences, got {N}")

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    src_c = src - mu_s
    dst_c = dst - mu_d

    var_s = float(np.mean(np.sum(src_c ** 2, axis=1)))
    H = src_c.T @ dst_c / N
    U, D, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = Vt.T @ S @ U.T

    if with_scale and var_s > 1e-12:
        s = float(np.trace(np.diag(D) @ S) / var_s)
    else:
        s = 1.0

    t = mu_d - s * R @ mu_s

    proj = (s * (R @ src.T)).T + t
    residuals = np.linalg.norm(dst - proj, axis=1)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    return s, R, t, rmse, residuals


def apply_sim3(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply Sim(3): p' = s · R · p + t. Works on (N, 3)."""
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return points
    return (s * (R @ points.T)).T + t


def apply_sim3_pose(pose_c2w: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Transform a c2w pose by Sim(3). Translates the camera center via Sim(3) and
    rotates the camera basis by R (scale doesn't affect the rotation block)."""
    pose = np.asarray(pose_c2w, dtype=np.float64)
    new_pose = np.eye(4)
    new_pose[:3, :3] = R @ pose[:3, :3]
    new_pose[:3, 3] = s * (R @ pose[:3, 3]) + t
    return new_pose


def build_c2w_from_world_to_cam(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """ColmapInterface gives world→cam (R, t); invert to camera→world."""
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    return c2w


# =========================================================================
#  2.  SfM-correspondence registration (the new primary path)
# =========================================================================

def equirect_unproject(u: np.ndarray, v: np.ndarray, depth: np.ndarray,
                        W: int, H: int) -> np.ndarray:
    """Inverse of the model's equirect projection. (u, v) → (φ, θ) → unit ray
    in camera frame; multiplied by depth → 3D point in camera-local coords."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    phi = (u / W - 0.5) * 2.0 * np.pi
    theta = -(v / H - 0.5) * np.pi
    dx = np.cos(theta) * np.sin(phi)
    dy = -np.sin(theta)
    dz = np.cos(theta) * np.cos(phi)
    return np.stack([dx, dy, dz], axis=-1) * depth[..., None]


def collect_frame_correspondences(out: dict, frame_idx: int, fid: int, ci,
                                    W: int, H: int,
                                    valid_mask_2d=None,
                                    dmin: float = 0.1,
                                    dmax: float = 50.0):
    """Build (src_local, dst_colmap) correspondences for one frame.

    src_local : (M, 3) in PanoVGGT batch-local world frame
    dst_colmap: (M, 3) the SfM tie-points in COLMAP world frame
    """
    from colmap_interface import DepthProjection  # noqa: PLC0415

    # NOTE: despite the variable name `world_pts`, colmap_interface's
    # spherical_frame_depth_samples returns points in the RIG's camera frame
    # (computed as `points_xyz @ R.T + t`). We invert that back to world frame
    # below using the rig's world→cam (R, t).
    uvd, cam_pts = ci.get_frame_depth_samples(fid, DepthProjection.EQUIRECTANGULAR, W, H)
    if len(uvd) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))

    u = uvd[:, 0]
    v = uvd[:, 1]

    # Nearest-neighbour pixel indices (drop samples that round outside bounds)
    u_idx = np.round(u).astype(np.int64)
    v_idx = np.round(v).astype(np.int64)
    keep = (u_idx >= 0) & (u_idx < W) & (v_idx >= 0) & (v_idx < H)
    u_idx = np.clip(u_idx, 0, W - 1)
    v_idx = np.clip(v_idx, 0, H - 1)

    # Drop samples landing on masked pixels
    if valid_mask_2d is not None:
        keep &= valid_mask_2d[v_idx, u_idx]

    # Sample predicted radial depth at the pixel
    depth_map = out["depth"][frame_idx]
    d_pred = depth_map[v_idx, u_idx].astype(np.float64)
    keep &= np.isfinite(d_pred)
    keep &= (d_pred >= dmin) & (d_pred <= dmax)

    if not keep.any():
        return np.zeros((0, 3)), np.zeros((0, 3))

    u = u[keep]
    v = v[keep]
    d_pred = d_pred[keep]
    cam_pts = np.asarray(cam_pts)[keep].astype(np.float64)

    # Invert cam→world for the rig: points_in_cam = world_xyz @ R.T + t
    # => world_xyz = (points_in_cam - t) @ R
    frame_info = ci.get_frame_info(fid)
    R_w2c = np.asarray(frame_info["R"], dtype=np.float64)
    t_w2c = np.asarray(frame_info["t"], dtype=np.float64).reshape(3)
    dst_world = (cam_pts - t_w2c) @ R_w2c

    # Unproject (u, v, d_pred) into camera-local 3D, then transform to
    # PanoVGGT batch-local world using the predicted c2w pose.
    p_cam = equirect_unproject(u, v, d_pred, W, H)
    c2w = np.asarray(out["camera_poses"][frame_idx], dtype=np.float64)
    src_local = (c2w[:3, :3] @ p_cam.T).T + c2w[:3, 3]
    return src_local, dst_world


def collect_batch_correspondences(out: dict, frame_ids: List[int], ci,
                                    valid_masks=None,
                                    dmin: float = 0.1,
                                    dmax: float = 50.0):
    """Concatenate per-frame correspondences across the batch.

    Returns (src, dst, per_frame_counts).
    Frames with zero contributing samples are kept in per_frame_counts as 0.
    """
    H, W = out["depth"].shape[-2:]
    src_parts: List[np.ndarray] = []
    dst_parts: List[np.ndarray] = []
    counts: List[int] = []
    for s, fid in enumerate(frame_ids):
        mask_2d = valid_masks[s] if valid_masks is not None else None
        src_s, dst_s = collect_frame_correspondences(
            out, s, fid, ci, W, H, valid_mask_2d=mask_2d, dmin=dmin, dmax=dmax)
        src_parts.append(src_s)
        dst_parts.append(dst_s)
        counts.append(len(src_s))
    if sum(counts) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), counts
    src = np.concatenate(src_parts, axis=0)
    dst = np.concatenate(dst_parts, axis=0)
    return src, dst, counts


def ransac_umeyama_sim3(src: np.ndarray, dst: np.ndarray, *,
                         eps_rel: float = 0.05,
                         max_iters: int = 2000,
                         min_inliers: int = 50,
                         early_exit_ratio: float = 0.95,
                         seed: int = 0) -> Optional[dict]:
    """RANSAC-wrapped Umeyama for 3D ↔ 3D Sim(3) registration.

    Inlier test: ‖dst - (s R src + t)‖ / scene_radius < eps_rel,
    where scene_radius = median ‖dst_i - centroid(dst)‖.

    Returns None if no model with ≥ min_inliers inliers was found.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    N = src.shape[0]
    if N < 3 or N != dst.shape[0]:
        return None

    centroid_dst = dst.mean(axis=0)
    scene_radius = float(np.median(np.linalg.norm(dst - centroid_dst, axis=1)))
    if not np.isfinite(scene_radius) or scene_radius < 1e-9:
        scene_radius = 1.0
    threshold = eps_rel * scene_radius

    rng = np.random.default_rng(seed)
    best_inliers: Optional[np.ndarray] = None
    best_count = 0
    n_iters = 0
    for it in range(int(max_iters)):
        n_iters = it + 1
        try:
            idx = rng.choice(N, size=3, replace=False)
            s, R, t, _, _ = umeyama_sim3(src[idx], dst[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        proj = (s * (R @ src.T)).T + t
        residuals = np.linalg.norm(dst - proj, axis=1)
        inliers = residuals < threshold
        n_in = int(inliers.sum())
        if n_in > best_count:
            best_count = n_in
            best_inliers = inliers
            if n_in / N >= early_exit_ratio:
                break

    if best_inliers is None or best_count < int(min_inliers):
        return None

    # Refit on all inliers
    s, R, t, _, _ = umeyama_sim3(src[best_inliers], dst[best_inliers])
    if not np.isfinite(s) or s <= 0:
        return None
    proj = (s * (R @ src.T)).T + t
    residuals = np.linalg.norm(dst - proj, axis=1)
    inliers = residuals < threshold
    n_in = int(inliers.sum())
    if n_in < int(min_inliers):
        return None
    rmse = float(np.sqrt(np.mean(residuals[inliers] ** 2)))

    return {
        "scale": float(s),
        "R": R,
        "t": t,
        "inliers": inliers,
        "residuals": residuals,
        "num_inliers": n_in,
        "inlier_ratio": float(n_in / N),
        "rmse": rmse,
        "scene_radius": scene_radius,
        "threshold": float(threshold),
        "n_iters": int(n_iters),
        "n_total": int(N),
    }


# =========================================================================
#  3.  PLY helpers
# =========================================================================

def write_trajectory_ply(centers: np.ndarray, colors: np.ndarray, out_path: str) -> None:
    """Write camera centers as a coloured point cloud."""
    if centers.size == 0:
        return
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(centers, dtype=np.float64))
    rgb = np.asarray(colors, dtype=np.float64)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    o3d.io.write_point_cloud(out_path, pcd)


def write_frustum_trajectory_ply(poses_c2w: List[np.ndarray], scale: float,
                                  colors: List[tuple], out_path: str) -> None:
    """Concatenate per-pose frustum meshes and write a single coloured TriangleMesh PLY."""
    if not poses_c2w:
        return
    merged: Optional[o3d.geometry.TriangleMesh] = None
    for pose, color in zip(poses_c2w, colors):
        m = _camera_frustum_mesh(pose, scale=scale, color=color)
        merged = m if merged is None else merged + m
    if merged is None:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    o3d.io.write_triangle_mesh(out_path, merged)


def merge_plys(paths: List[str], out_path: str, voxel_size: float = 0.0) -> int:
    """Concatenate point-cloud PLYs into one. Returns final point count.
    If voxel_size > 0, voxel-downsamples the merged cloud."""
    if not paths:
        return 0
    merged = o3d.geometry.PointCloud()
    for p in paths:
        if not os.path.isfile(p):
            print(f"[merge] missing {p}; skipping")
            continue
        pcd = o3d.io.read_point_cloud(p)
        merged += pcd
    if len(merged.points) == 0:
        return 0
    if voxel_size and voxel_size > 0:
        merged = merged.voxel_down_sample(float(voxel_size))
        print(f"[merge] voxel-downsampled (size={voxel_size}): {len(merged.points):,} points")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    o3d.io.write_point_cloud(out_path, merged)
    return len(merged.points)


# =========================================================================
#  3.  Mask helper (from ColmapInterface)
# =========================================================================

def _build_mask_array_from_colmap(ci, frame_ids: List[int],
                                   H: int, W: int) -> Optional[np.ndarray]:
    """Stack per-frame masks from ColmapInterface.get_keyframe_mask().

    Returns (S, H, W) bool array (True = valid), or None if ColmapInterface
    can't produce masks for any frame in this batch.
    """
    masks = []
    any_real = False
    for fid in frame_ids:
        try:
            m = ci.get_keyframe_mask(fid, W, H)
        except Exception as e:
            print(f"  [mask] frame {fid}: get_keyframe_mask failed ({e}); keeping all")
            m = None
        if m is None:
            masks.append(np.ones((H, W), dtype=bool))
        else:
            arr = np.asarray(m)
            if arr.shape != (H, W):
                arr = cv2.resize(arr.astype(np.uint8), (W, H),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
            else:
                arr = arr.astype(bool)
            masks.append(arr)
            any_real = True
    if not any_real:
        return None
    return np.stack(masks, axis=0)


def _apply_mask_array(out: dict, valids: np.ndarray) -> None:
    """Set masked-out pixels to NaN in depth/points/images (in place)."""
    if valids is None:
        return
    invalid = ~valids
    if out.get("depth") is not None:
        d = out["depth"].astype(np.float32, copy=False)
        d[invalid] = np.nan
        out["depth"] = d
    if out.get("radial_depth") is not None:
        rd = out["radial_depth"].astype(np.float32, copy=False)
        rd[invalid] = np.nan
        out["radial_depth"] = rd
    for k in ("points", "world_points", "local_points"):
        if out.get(k) is not None:
            arr = out[k].astype(np.float32, copy=False)
            arr[invalid] = np.nan
            out[k] = arr
    if out.get("images") is not None and out["images"].ndim == 4 and out["images"].shape[-1] == 3:
        imgs = out["images"].astype(np.float32, copy=False)
        imgs[invalid] = 0.0
        out["images"] = imgs
    print(f"[mask] applied ColmapInterface masks: avg valid = {100.0 * valids.mean():.1f}%")


# =========================================================================
#  4.  Image loading (panoramas)
# =========================================================================

def _load_panoramas_as_tensor(paths: List[Path]) -> torch.Tensor:
    """Load panorama files and resize each to (518, 1036) RGB tensor."""
    to_tensor = transforms.ToTensor()
    tensors = []
    for i, p in enumerate(paths):
        try:
            img = Image.open(str(p)).convert("RGB")
            img = img.resize((_TARGET_W, _TARGET_H), Image.Resampling.LANCZOS)
            tensors.append(to_tensor(img))
            if i == 0 or i == len(paths) - 1:
                print(f"  frame {i}: {p.name}")
        except Exception as e:
            print(f"  skip {p.name}: {e}")
    if not tensors:
        return torch.empty(0)
    stacked = torch.stack(tensors, dim=0)
    print(f"  tensor shape: {tuple(stacked.shape)}  (N, C, H, W)")
    return stacked


# =========================================================================
#  5.  Per-batch processing
# =========================================================================

def _register_sim3_pose(pred_poses: np.ndarray, colmap_c2w_list: List[np.ndarray],
                          args) -> dict:
    """v1 path: Umeyama on N predicted vs N COLMAP camera centers."""
    pred_centers = np.asarray(pred_poses)[:, :3, 3]
    colmap_centers = np.stack([p[:3, 3] for p in colmap_c2w_list], axis=0)
    N = len(pred_centers)
    if N < 3:
        return {"ok": False,
                "reason": f"need ≥3 frames for pose Umeyama, got {N}",
                "diagnostics": {}}
    s, R, t, rmse, residuals = umeyama_sim3(pred_centers, colmap_centers, with_scale=True)
    median_dist = float(np.median(np.linalg.norm(colmap_centers - colmap_centers.mean(0), axis=1)))
    rel_rmse = rmse / max(median_dist, 1e-9)
    print(f"[sim3/pose] s={s:.4f}  RMSE={rmse:.4f}  (rel={rel_rmse*100:.1f}% of median camera spread)")
    print(f"[sim3/pose] per-frame residuals: min={residuals.min():.4f}  "
          f"median={np.median(residuals):.4f}  max={residuals.max():.4f}")
    if s <= 0:
        return {"ok": False, "reason": f"non-positive scale {s}",
                "diagnostics": {"residuals": residuals.tolist()}}
    if rel_rmse > args.sim3_rmse_max:
        return {"ok": False,
                "reason": f"RMSE/median > {args.sim3_rmse_max} (got {rel_rmse:.3f})",
                "diagnostics": {"residuals": residuals.tolist()}}
    return {
        "ok": True, "method": "pose",
        "scale": float(s), "R": R, "t": t,
        "rmse": rmse, "rel_rmse": rel_rmse,
        "n_correspondences": N, "n_inliers": N, "inlier_ratio": 1.0,
        "diagnostics": {
            "median_camera_spread": median_dist,
            "residuals": residuals.tolist(),
        },
    }


def _register_sim3_sfm(out: dict, frame_ids: List[int], ci,
                        valid_masks: Optional[np.ndarray], args) -> dict:
    """v2 path: batch-joint Sim(3) over SfM↔depth correspondences with RANSAC."""
    src, dst, per_frame_counts = collect_batch_correspondences(
        out, frame_ids, ci, valid_masks=valid_masks,
        dmin=args.sim3_dmin, dmax=args.sim3_dmax)
    n_total = int(len(src))
    print(f"[sim3/sfm] correspondences: total={n_total}  per-frame={per_frame_counts}")
    if n_total < args.sim3_min_correspondences:
        return {
            "ok": False,
            "reason": f"too few correspondences ({n_total} < {args.sim3_min_correspondences})",
            "diagnostics": {"per_frame_counts": per_frame_counts, "n_total": n_total},
        }
    res = ransac_umeyama_sim3(
        src, dst,
        eps_rel=float(args.sim3_inlier_eps),
        max_iters=int(args.sim3_max_iters),
        min_inliers=int(args.sim3_min_inliers),
    )
    if res is None:
        return {
            "ok": False,
            "reason": f"RANSAC failed: no model with ≥{args.sim3_min_inliers} inliers",
            "diagnostics": {"per_frame_counts": per_frame_counts, "n_total": n_total},
        }
    if res["inlier_ratio"] < args.sim3_min_inlier_ratio:
        return {
            "ok": False,
            "reason": (f"inlier ratio {res['inlier_ratio']:.3f} < "
                       f"{args.sim3_min_inlier_ratio}"),
            "diagnostics": {
                "per_frame_counts": per_frame_counts,
                "n_total": n_total,
                "num_inliers": res["num_inliers"],
                "inlier_ratio": res["inlier_ratio"],
            },
        }
    s, R, t = res["scale"], res["R"], res["t"]
    rel_rmse = res["rmse"] / max(res["scene_radius"], 1e-9)
    print(f"[sim3/sfm] s={s:.4f}  inliers={res['num_inliers']}/{n_total} "
          f"({res['inlier_ratio']*100:.1f}%)  RMSE={res['rmse']:.4f}  "
          f"iters={res['n_iters']}  threshold={res['threshold']:.4f}")
    return {
        "ok": True, "method": "sfm",
        "scale": float(s), "R": R, "t": t,
        "rmse": res["rmse"], "rel_rmse": rel_rmse,
        "n_correspondences": n_total, "n_inliers": res["num_inliers"],
        "inlier_ratio": res["inlier_ratio"],
        "diagnostics": {
            "per_frame_counts": per_frame_counts,
            "scene_radius": res["scene_radius"],
            "threshold": res["threshold"],
            "n_iters": res["n_iters"],
            "n_total": n_total,
        },
    }


def process_batch(batch_idx: int, frame_ids: List[int], ci,
                  model, args, output_root: str) -> dict:
    """Run inference + filter + Sim(3) registration for one batch.

    Returns a dict suitable for the global manifest.
    """
    batch_dir = os.path.join(output_root, f"batch_{batch_idx:04d}")
    os.makedirs(batch_dir, exist_ok=True)

    # ── 5.1 Resolve frame inputs ─────────────────────────────────────────
    frame_infos = []
    keyframe_paths: List[Path] = []
    colmap_c2w_list: List[np.ndarray] = []
    keyframe_names: List[str] = []
    for fid in frame_ids:
        info = ci.get_frame_info(fid)
        kp = info["keyframe_path"]
        if kp is None or not Path(kp).exists():
            return {
                "batch_idx": batch_idx, "status": "skipped",
                "reason": f"keyframe missing for frame {fid}: {kp}",
                "frame_ids": list(frame_ids),
            }
        frame_infos.append(info)
        keyframe_paths.append(Path(kp))
        keyframe_names.append(info["keyframe_name"])
        colmap_c2w_list.append(build_c2w_from_world_to_cam(info["R"], info["t"]))

    print(f"\n=== Batch {batch_idx:04d}: {len(frame_ids)} frame(s) "
          f"({keyframe_names[0]} … {keyframe_names[-1]}) ===")

    # Write keyframes manifest early so failures are still inspectable
    with open(os.path.join(batch_dir, "keyframes.txt"), "w") as fh:
        for fid, name, kp in zip(frame_ids, keyframe_names, keyframe_paths):
            fh.write(f"{fid}\t{name}\t{kp}\n")

    # ── 5.2 Load + inference ─────────────────────────────────────────────
    imgs = _load_panoramas_as_tensor(keyframe_paths)
    if imgs.numel() == 0 or imgs.shape[0] != len(frame_ids):
        return {
            "batch_idx": batch_idx, "status": "skipped",
            "reason": f"failed to load all panoramas ({imgs.shape[0]}/{len(frame_ids)})",
            "frame_ids": list(frame_ids),
        }
    out = forward_pass(imgs, model)

    # ── 5.3 ColmapInterface masks (auto) ─────────────────────────────────
    valids = _build_mask_array_from_colmap(ci, frame_ids, _TARGET_H, _TARGET_W)
    _apply_mask_array(out, valids)

    # ── 5.4 Filters ──────────────────────────────────────────────────────
    # _apply_filters now also returns keep_px (S, H, W) — per-pixel mask
    # combining filters 1, 2, 6. We use it to mask the dmap before saving so
    # the dmap stays consistent with pointcloud_filtered.ply.
    pcd_local, _, keep_px = _apply_filters(
        out, output_dir=batch_dir,
        apply_basic=args.filter_enabled,
        apply_consensus=args.filter_consensus,
        max_depth=args.max_depth, depth_grad=args.depth_grad,
        outlier_neighbors=args.outlier_neighbors, outlier_std=args.outlier_std,
        voxel_size=args.voxel_size,
        consensus_eps=args.consensus_eps, consensus_min=args.consensus_min,
    )

    # Save raw predictions (numpy)
    saveable = {k: v for k, v in out.items()
                if k not in ("depth_viz_paths", "comparison_paths", "ply_files", "colmap_dir")}
    np.savez(os.path.join(batch_dir, "predictions.npz"), **saveable)

    if pcd_local is None or len(pcd_local.points) == 0:
        return {
            "batch_idx": batch_idx, "status": "skipped",
            "reason": "no filtered points produced",
            "frame_ids": list(frame_ids),
        }

    # ── 5.5 Sim(3) registration (sfm or pose) ────────────────────────────
    pred_poses = out.get("camera_poses")
    if pred_poses is None:
        return {
            "batch_idx": batch_idx, "status": "skipped",
            "reason": "model returned no camera_poses",
            "frame_ids": list(frame_ids),
        }
    colmap_centers = np.stack([p[:3, 3] for p in colmap_c2w_list], axis=0)

    if args.registration == "sfm":
        reg = _register_sim3_sfm(out, frame_ids, ci, valids, args)
    else:
        reg = _register_sim3_pose(pred_poses, colmap_c2w_list, args)

    if not reg["ok"]:
        return {
            "batch_idx": batch_idx, "status": "skipped",
            "reason": f"Sim3 [{args.registration}] failed: {reg['reason']}",
            "frame_ids": list(frame_ids),
            "registration_diagnostics": reg.get("diagnostics", {}),
        }

    s, R, t = reg["scale"], reg["R"], reg["t"]
    rmse, rel_rmse = reg["rmse"], reg["rel_rmse"]

    # Save sim3 + registration diagnostics
    with open(os.path.join(batch_dir, "sim3.json"), "w") as fh:
        json.dump({
            "method": reg["method"],
            "scale": float(s), "R": R.tolist(), "t": t.tolist(),
            "rmse": rmse, "rel_rmse": rel_rmse,
            "n_frames": len(frame_ids),
            "n_correspondences": reg["n_correspondences"],
            "n_inliers": reg["n_inliers"],
            "inlier_ratio": reg["inlier_ratio"],
        }, fh, indent=2)
    with open(os.path.join(batch_dir, "registration.json"), "w") as fh:
        json.dump({
            "method": reg["method"],
            "frame_ids": list(map(int, frame_ids)),
            "keyframe_names": keyframe_names,
            "colmap_centers": colmap_centers.tolist(),
            "predicted_centers_local": np.asarray(pred_poses)[:, :3, 3].tolist(),
            "diagnostics": reg.get("diagnostics", {}),
        }, fh, indent=2,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    # ── 5.5.5 Save transformed (COLMAP-scaled) radial depth maps ─────────
    # Only s matters for radial depth: ‖sR(P-C)‖ = s · ‖P-C‖.
    dmaps_dir = os.path.join(output_root, "dmaps")
    os.makedirs(dmaps_dir, exist_ok=True)
    dmap_paths: List[str] = []
    depth_arr = out.get("depth")
    if depth_arr is not None:
        for s_idx, name in enumerate(keyframe_names):
            d_local = depth_arr[s_idx]                # (H, W) float, NaN at masked px
            d_colmap = (float(s) * d_local).astype(np.float32, copy=False)
            # Apply per-pixel keep_px (filters 1+2+6) so the dmap matches the
            # filtered cloud — pixels excluded from pointcloud_filtered.ply
            # should be 0 in the dmap too.
            if keep_px is not None:
                d_colmap = np.where(keep_px[s_idx], d_colmap, 0.0).astype(np.float32)
            # codebase convention: invalid pixels = 0 (not NaN). fuse_depthmaps and
            # register_to_colmap test validity with `dmap > 0`.
            d_colmap = np.where(np.isfinite(d_colmap), d_colmap, 0.0).astype(np.float32)
            p = os.path.join(dmaps_dir, f"{name}.npy")
            np.save(p, d_colmap)
            dmap_paths.append(p)
        print(f"[batch] saved {len(dmap_paths)} transformed depth map(s) → {dmaps_dir}/")

    # ── 5.6 Apply Sim(3) ──────────────────────────────────────────────────
    pts_local = np.asarray(pcd_local.points)
    cols = np.asarray(pcd_local.colors)
    pts_world = apply_sim3(pts_local, s, R, t)
    pcd_colmap = o3d.geometry.PointCloud()
    pcd_colmap.points = o3d.utility.Vector3dVector(pts_world)
    pcd_colmap.colors = o3d.utility.Vector3dVector(cols)
    colmap_pcd_path = os.path.join(batch_dir, "ply_output", "pointcloud_colmap.ply")
    os.makedirs(os.path.dirname(colmap_pcd_path), exist_ok=True)
    o3d.io.write_point_cloud(colmap_pcd_path, pcd_colmap)
    print(f"[batch] saved transformed cloud → {colmap_pcd_path}  ({len(pcd_colmap.points):,} points)")

    transformed_poses = [apply_sim3_pose(p, s, R, t) for p in pred_poses]

    torch.cuda.empty_cache()
    gc.collect()

    return {
        "batch_idx": batch_idx,
        "status": "ok",
        "frame_ids": list(map(int, frame_ids)),
        "keyframe_names": keyframe_names,
        "sim3": {
            "method": reg["method"],
            "scale": float(s), "R": R.tolist(), "t": t.tolist(),
            "rmse": rmse, "rel_rmse": rel_rmse,
            "n_correspondences": reg["n_correspondences"],
            "n_inliers": reg["n_inliers"],
            "inlier_ratio": reg["inlier_ratio"],
        },
        "n_points_local": int(len(pts_local)),
        "n_points_colmap": int(len(pcd_colmap.points)),
        "predicted_poses_colmap": [p.tolist() for p in transformed_poses],
        "colmap_centers": colmap_centers.tolist(),
        "transformed_pred_centers": [p[:3, 3].tolist() for p in transformed_poses],
        "dmap_paths": dmap_paths,
        "batch_dir": batch_dir,
    }


# =========================================================================
#  6.  Merge step
# =========================================================================

def merge_outputs(output_root: str, batch_results: List[dict],
                   merge_voxel_size: float = 0.0) -> None:
    successes = [b for b in batch_results if b.get("status") == "ok"]
    if not successes:
        print("[merge] no successful batches; nothing to merge.")
        return

    # Merged cloud
    cloud_paths = [os.path.join(b["batch_dir"], "ply_output", "pointcloud_colmap.ply")
                   for b in successes]
    merged_path = os.path.join(output_root, "merged.ply")
    n_pts = merge_plys(cloud_paths, merged_path, voxel_size=merge_voxel_size)
    print(f"[merge] merged.ply: {n_pts:,} points")

    # Trajectories (centers)
    pred_centers = []
    colmap_centers = []
    pred_colors = []
    colmap_colors = []
    cmap = __import__("matplotlib").colormaps.get_cmap("gist_rainbow")
    n_batches = len(successes)
    for k, b in enumerate(successes):
        bcol = np.array(cmap(k / max(n_batches - 1, 1))[:3]) * 0.8 + 0.2
        for c in b["transformed_pred_centers"]:
            pred_centers.append(c)
            pred_colors.append(bcol)
        for c in b["colmap_centers"]:
            colmap_centers.append(c)
            colmap_colors.append([1.0, 1.0, 1.0])  # white = COLMAP ground truth

    if pred_centers:
        write_trajectory_ply(np.asarray(pred_centers), np.asarray(pred_colors),
                              os.path.join(output_root, "trajectory_predicted.ply"))
    if colmap_centers:
        write_trajectory_ply(np.asarray(colmap_centers), np.asarray(colmap_colors),
                              os.path.join(output_root, "trajectory_colmap.ply"))

    # Frustum trajectory: scale relative to merged-cloud scene scale
    merged = o3d.io.read_point_cloud(merged_path)
    if len(merged.points) > 0:
        pts = np.asarray(merged.points)
        lo, hi = np.percentile(pts, 5, axis=0), np.percentile(pts, 95, axis=0)
        scene_scale = float(np.linalg.norm(hi - lo))
        frustum_scale = max(scene_scale * 0.005, 1e-3)
        print(f"[merge] scene scale ≈ {scene_scale:.3f}; frustum size = {frustum_scale:.4f}")

        all_poses: List[np.ndarray] = []
        all_colors: List[tuple] = []
        for k, b in enumerate(successes):
            bcol = tuple((np.array(cmap(k / max(n_batches - 1, 1))[:3]) * 0.8 + 0.2).tolist())
            for pose in b["predicted_poses_colmap"]:
                all_poses.append(np.asarray(pose, dtype=np.float64))
                all_colors.append(bcol)
        write_frustum_trajectory_ply(
            all_poses, frustum_scale, all_colors,
            os.path.join(output_root, "camera_frustum_trajectory.ply"))
        print(f"[merge] camera_frustum_trajectory.ply: {len(all_poses)} frustums")


# =========================================================================
#  7.  CLI + main
# =========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="PanoVGGT batch reconstruction anchored to COLMAP.")

    # COLMAP inputs
    p.add_argument("--workfolder", "-w", required=True, type=Path,
                   help="COLMAP workfolder (dataset root).")
    p.add_argument("--colmap-folder", "-m", type=Path, default=Path("sparse"),
                   help="Sparse model folder (relative to workfolder, default 'sparse').")
    p.add_argument("--panorama-folder", "-p", type=Path, default=Path("keyframes"),
                   help="Equirect panorama folder (relative to workfolder).")
    p.add_argument("--image-folder", type=Path, default=Path("images_cubemap"),
                   help="Cubemap-face folder (relative to workfolder).")
    p.add_argument("--mask-folder", type=Path, default=None,
                   help="Optional folder of per-keyframe masks (matched by "
                        "keyframe_name + '.png'). Passed to ColmapInterface so "
                        "get_keyframe_mask() returns user masks. Black pixels = invalid.")
    p.add_argument("--n-min-tracks", type=int, default=3)
    p.add_argument("--metric-scale", type=float, default=1.0)

    # PanoVGGT model
    p.add_argument("--config", default="training/config/default.yaml")
    p.add_argument("--checkpoint", default="checkpoints/model.pt")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])

    # Batch control
    p.add_argument("--output", "-o", required=True, help="Output root folder.")
    p.add_argument("--batch-size", "-N", type=int, default=6,
                   help="Frames per batch (default 6).")
    p.add_argument("--start-frame-idx", type=int, default=0,
                   help="Starting index into sorted frame_ids (default 0).")
    p.add_argument("--max-batches", type=int, default=0,
                   help="Stop after this many batches (0 = all).")

    # Filtering (inherits semantics from infer.py)
    p.add_argument("--filter", dest="filter_enabled", action="store_true",
                   help="Enable filters 1+2+4+5 per batch.")
    p.add_argument("--max-depth", type=float, default=None)
    p.add_argument("--depth-grad", type=float, default=0.3)
    p.add_argument("--outlier-neighbors", type=int, default=20)
    p.add_argument("--outlier-std", type=float, default=2.0)
    p.add_argument("--voxel-size", type=float, default=None)
    p.add_argument("--filter-consensus", dest="filter_consensus", action="store_true",
                   help="Enable filter 6 (cross-frame consensus) per batch.")
    p.add_argument("--consensus-eps", type=float, default=0.05)
    p.add_argument("--consensus-min", type=int, default=2)

    # Registration method
    p.add_argument("--registration", choices=["sfm", "pose"], default="sfm",
                   help="sfm (default) = batch-joint Sim(3) over SfM/depth "
                        "3D-3D correspondences with RANSAC. "
                        "pose = Umeyama on predicted vs COLMAP camera centers.")

    # Sim(3) sanity / RANSAC parameters
    p.add_argument("--sim3-rmse-max", type=float, default=0.2,
                   help="(pose path) Max ratio of Umeyama RMSE to median COLMAP "
                        "camera spread before the batch is rejected (default 0.2).")
    p.add_argument("--sim3-inlier-eps", type=float, default=0.05,
                   help="(sfm path) Inlier threshold as a fraction of scene_radius "
                        "(default 0.05 = 5%%).")
    p.add_argument("--sim3-max-iters", type=int, default=2000,
                   help="(sfm path) RANSAC iterations (default 2000).")
    p.add_argument("--sim3-min-correspondences", type=int, default=100,
                   help="(sfm path) Minimum total correspondences in the batch "
                        "before attempting RANSAC (default 100).")
    p.add_argument("--sim3-min-inliers", type=int, default=50,
                   help="(sfm path) Minimum RANSAC inliers to accept the fit "
                        "(default 50).")
    p.add_argument("--sim3-min-inlier-ratio", type=float, default=0.2,
                   help="(sfm path) Minimum inlier ratio to accept the fit "
                        "(default 0.2 = 20%%).")
    p.add_argument("--sim3-dmin", type=float, default=0.1,
                   help="(sfm path) Min predicted radial depth to include a "
                        "correspondence (default 0.1).")
    p.add_argument("--sim3-dmax", type=float, default=50.0,
                   help="(sfm path) Max predicted radial depth to include a "
                        "correspondence (default 50.0).")

    # Merge
    p.add_argument("--merge-voxel-size", type=float, default=0.0,
                   help="Voxel size for the final merged.ply downsample (0 = off).")

    return p.parse_args()


def main():
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    output_root = os.path.abspath(args.output)
    os.makedirs(output_root, exist_ok=True)

    print("=" * 62)
    print("  PanoVGGT · COLMAP-anchored batch reconstruction")
    print("=" * 62)

    # ── ColmapInterface (lazy import — pulls in pycolmap + parallel_executor) ─
    from colmap_interface import ColmapInterface  # noqa: PLC0415

    workfolder = Path(args.workfolder).resolve()
    ci = ColmapInterface(
        workfolder=workfolder,
        model_path=args.colmap_folder,
        image_folder=args.image_folder,
        panorama_folder=args.panorama_folder,
        mask_folder=(workfolder / args.mask_folder) if args.mask_folder is not None else None,
        n_min_tracks=args.n_min_tracks,
        metric_scale=args.metric_scale,
    )
    print(f"[colmap] info: {ci.get_info()}")

    frame_ids = sorted(ci.frame_ids())
    print(f"[colmap] {len(frame_ids)} frame(s) total.")
    if args.start_frame_idx > 0:
        frame_ids = frame_ids[args.start_frame_idx:]
    if not frame_ids:
        print("Nothing to process after --start-frame-idx.")
        return

    # ── Model ─────────────────────────────────────────────────────────────
    model = load_model(args.config, args.checkpoint, args.device)
    model.eval().to(args.device)
    print(f"[PanoVGGT] Model ready on {args.device}")

    # ── Batch loop ────────────────────────────────────────────────────────
    N = int(args.batch_size)
    if N < 3:
        print(f"WARNING: --batch-size {N} < 3; Umeyama Sim(3) needs ≥3 frames; "
              f"batches will be skipped.")
    batches = [frame_ids[i:i + N] for i in range(0, len(frame_ids), N)]
    if args.max_batches > 0:
        batches = batches[:args.max_batches]

    print(f"[batch] {len(batches)} batch(es) of up to {N} frame(s).")
    t_all = time.time()
    batch_results = []
    for idx, fids in enumerate(batches):
        t_batch = time.time()
        try:
            r = process_batch(idx, fids, ci, model, args, output_root)
        except Exception as e:
            r = {"batch_idx": idx, "status": "error", "reason": str(e),
                 "frame_ids": list(map(int, fids))}
            print(f"[batch {idx:04d}] ERROR: {e}")
            import traceback
            traceback.print_exc()
        r["elapsed_s"] = round(time.time() - t_batch, 3)
        print(f"[batch {idx:04d}] {r.get('status','?')}  elapsed={r['elapsed_s']:.2f}s")
        batch_results.append(r)

    elapsed = time.time() - t_all
    timings = [r["elapsed_s"] for r in batch_results if "elapsed_s" in r]
    if timings:
        ts = np.asarray(timings)
        print(f"\n[batch] processed {len(batches)} batch(es) in {elapsed:.1f}s "
              f"(per-batch: min={ts.min():.2f}s  mean={ts.mean():.2f}s  "
              f"max={ts.max():.2f}s).")
    else:
        print(f"\n[batch] processed {len(batches)} batch(es) in {elapsed:.1f}s.")
    n_ok = sum(1 for r in batch_results if r.get("status") == "ok")
    n_skip = sum(1 for r in batch_results if r.get("status") == "skipped")
    n_err = sum(1 for r in batch_results if r.get("status") == "error")
    print(f"[batch] ok={n_ok}  skipped={n_skip}  error={n_err}")

    # ── Manifest ──────────────────────────────────────────────────────────
    manifest = {
        "output_root": output_root,
        "args": {k: (str(v) if isinstance(v, Path) else v)
                  for k, v in vars(args).items()},
        "n_frames_total": len(frame_ids) + args.start_frame_idx,
        "n_batches": len(batches),
        "summary": {"ok": n_ok, "skipped": n_skip, "error": n_err},
        "batches": [{k: v for k, v in r.items()
                     if k not in ("predicted_poses_colmap",)}
                     for r in batch_results],
    }
    with open(os.path.join(output_root, "batches.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)

    # ── Merge ─────────────────────────────────────────────────────────────
    merge_outputs(output_root, batch_results, merge_voxel_size=args.merge_voxel_size)

    print("=" * 62)
    print(f"  Done. Results in: {output_root}")
    print("=" * 62)


if __name__ == "__main__":
    sys.exit(main() or 0)
