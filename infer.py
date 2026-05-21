#!/usr/bin/env python3
"""
PanoVGGT — Standalone CLI for panoramic 3D reconstruction.

Example:
  python infer.py -i examples/youtube_zeroshot1 -o outputs/yt1
"""
import argparse
import gc
import os
import time

import cv2
import glob
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from omegaconf import OmegaConf
from torchvision import transforms

from panovggt.models.panovggt_model import PanoVGGTModel
from panovggt.utils.basic import (
    load_images_as_tensor,
    save_panorama_depth_visualizations,
    create_panorama_depth_comparison,
    create_panorama_depth_grid,
    save_pointcloud_and_cameras,
    save_cameras_as_colmap,
    predictions_to_glb,
)

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
_TARGET_H, _TARGET_W = 518, 1036  # PanoVGGT requires 2:1, divisible by patch_size=14


def load_model(config_path: str, checkpoint_path: str, device: str) -> PanoVGGTModel:
    cfg = OmegaConf.load(config_path)
    OmegaConf.resolve(cfg)
    mc = cfg.model
    model = PanoVGGTModel(
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        embed_dim=cfg.embed_dim,
        enable_camera=mc.enable_camera,
        enable_depth=mc.enable_depth,
        enable_point=mc.enable_point,
        aggregator=OmegaConf.to_container(mc.aggregator, resolve=True),
    )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    for key in ("model_state_dict", "model", "state_dict"):
        if key in ckpt:
            ckpt = ckpt[key]
            break
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[load] missing keys  : {missing[:5]}{'…' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[load] unexpected keys: {unexpected[:5]}{'…' if len(unexpected) > 5 else ''}")
    print("✅ PanoVGGT model loaded successfully.")
    return model


def _resolve_input(path: str):
    """Return (image_dir_for_loader, ordered_image_names).
    Supports: dir of images, dir/images/ layout, or .mp4 video."""
    if path.lower().endswith(".mp4"):
        return path, None
    if not os.path.isdir(path):
        raise ValueError(f"Input must be a directory or .mp4: {path}")
    sub = os.path.join(path, "images")
    if os.path.isdir(sub) and any(
        os.path.splitext(f)[1].lower() in _IMG_EXTS for f in os.listdir(sub)
    ):
        img_dir = sub
    else:
        img_dir = path
    names = sorted(
        f for f in os.listdir(img_dir)
        if os.path.splitext(f)[1].lower() in _IMG_EXTS
    )
    if not names:
        raise ValueError(f"No images found in {img_dir}")
    return img_dir, names


def _resolve_masks(mask_dir, image_names):
    """Match each image stem to a mask file in mask_dir.
    Mask stems may have a trailing _mask / -mask / _Mask / -Mask suffix.
    Returns a list aligned with image_names; entries are mask paths or None."""
    if mask_dir is None:
        return None
    if not os.path.isdir(mask_dir):
        raise ValueError(f"--mask-dir not a directory: {mask_dir}")
    mask_map = {}
    for p in glob.glob(os.path.join(mask_dir, "*")):
        if os.path.splitext(p)[1].lower() not in _IMG_EXTS:
            continue
        stem = Path(p).stem
        for suf in ("_mask", "-mask", "_Mask", "-Mask"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        mask_map[stem] = p
    result = []
    matched = 0
    for n in image_names:
        m = mask_map.get(Path(n).stem)
        if m is None:
            print(f"  [mask] no mask for '{Path(n).stem}' — all pixels kept")
        else:
            matched += 1
        result.append(m)
    print(f"[mask] matched {matched}/{len(image_names)} mask(s).")
    return result


def _load_valid_mask(mask_path, H=_TARGET_H, W=_TARGET_W):
    """Return a (H, W) bool array; True = valid pixel.
    Black pixels (all channels == 0) are treated as invalid."""
    if mask_path is None:
        return np.ones((H, W), dtype=bool)
    img = cv2.imread(mask_path)
    if img is None:
        print(f"  [mask] cannot read {mask_path}; keeping all pixels")
        return np.ones((H, W), dtype=bool)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_NEAREST)
    return np.any(img > 0, axis=-1)


def _apply_masks(out: dict, mask_paths):
    """Set masked-out pixels to NaN in depth / points / images so existing
    save utilities (which filter non-finite values) drop them naturally."""
    if mask_paths is None:
        return
    n = len(mask_paths)
    valids = np.stack([_load_valid_mask(m) for m in mask_paths], axis=0)  # (N, H, W) bool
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
    # Also blacken the RGB so the comparison grid matches what was masked
    if out.get("images") is not None and out["images"].ndim == 4 and out["images"].shape[-1] == 3:
        imgs = out["images"].astype(np.float32, copy=False)
        imgs[invalid] = 0.0
        out["images"] = imgs
    print(f"[mask] applied masks to {n} frame(s): "
          f"avg valid = {100.0 * valids.mean():.1f}%")


def forward_pass(imgs: torch.Tensor, model) -> dict:
    """Run PanoVGGT forward on a (N, 3, 518, 1036) tensor and return a numpy dict.

    The returned dict has the same keys as the demo: local_points, depth,
    camera_poses, world_points/points, images, plus z_depth and radial_depth.
    Mirrors the post-processing in `run()` so callers can drive batches directly.
    """
    device = next(model.parameters()).device
    if imgs.device != device:
        imgs = imgs.to(device)
    if imgs.numel() == 0:
        raise ValueError("forward_pass got an empty tensor.")

    print(f"[PanoVGGT] Running inference on {imgs.shape[0]} panoramic frame(s) …")
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        preds = model(imgs[None])
    print(f"[PanoVGGT] Forward pass: {time.time() - t0:.2f}s")

    preds["images"] = imgs[None].permute(0, 1, 3, 4, 2)
    if "world_points" in preds:
        preds["points"] = preds["world_points"]

    radial = None
    if preds.get("local_points") is not None:
        lp = preds["local_points"]
        radial = torch.norm(lp, dim=-1)
        preds["z_depth"] = lp[..., 2].clone()
    elif preds.get("depth") is not None:
        radial = preds["depth"].clone()
    elif "points" in preds and "camera_poses" in preds:
        cp = preds["camera_poses"][..., :3, 3][:, :, None, None, :]
        radial = torch.norm(preds["points"] - cp, dim=-1)
    if radial is not None:
        preds["radial_depth"] = radial
        preds["depth"] = radial

    out: dict = {}
    for k, v in preds.items():
        if isinstance(v, torch.Tensor):
            out[k] = (v.float() if v.dtype == torch.bfloat16 else v).cpu().numpy().squeeze(0)
        else:
            out[k] = v
    return out


def _depth_gradient_keep_mask(depth: np.ndarray, rel_threshold: float) -> np.ndarray:
    """Per-frame boolean mask (True = keep). Drops pixels at depth discontinuities.

    The gradient is computed on log-depth, which makes the threshold scale-invariant
    (∂log(d)/∂u ≈ (∂d/∂u) / d). Pixels with gradient magnitude above rel_threshold
    are considered 'flying pixels' at object edges.
    """
    out_keep = []
    for i in range(depth.shape[0]):
        d = depth[i].astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            ld = np.log(np.clip(d, 1e-6, None))
        gx = cv2.Sobel(ld, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ld, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        out_keep.append(np.isfinite(d) & (d > 0) & np.isfinite(grad) & (grad < rel_threshold))
    return np.stack(out_keep, axis=0)


def _consensus_keep_mask(points_world: np.ndarray, camera_poses: np.ndarray,
                          depths: np.ndarray, eps: float, min_supports: int) -> np.ndarray:
    """Filter 6 — cross-frame depth consensus.

    For each world-space point P, project into every frame j (equirectangular),
    sample depth_j at the projected pixel, and compare to ||P - center_j||.
    Keep P if at least `min_supports` frames agree to within relative `eps`.
    """
    S, H, W = depths.shape
    N = points_world.shape[0]
    if S < 2:
        print(f"[filter6] consensus needs ≥2 frames; have {S}; skipping.")
        return np.ones(N, dtype=bool)
    if N == 0:
        return np.zeros(0, dtype=bool)

    # world → camera_j  (camera_poses is c2w; invert to get w2c)
    w2cs = np.linalg.inv(camera_poses.astype(np.float64))  # (S, 4, 4)

    pts_h = np.concatenate([points_world.astype(np.float64),
                            np.ones((N, 1), dtype=np.float64)], axis=1)  # (N, 4)

    supports = np.zeros((N, S), dtype=bool)
    for j in range(S):
        p_cam = (w2cs[j] @ pts_h.T).T[:, :3]  # (N, 3) in frame j
        dist = np.linalg.norm(p_cam, axis=1)
        good = dist > 1e-6

        # Inverse of model's equirectangular convention
        #   phi   = atan2(x, z)         ∈ (-π, π]
        #   theta = asin(-y / dist)     ∈ [-π/2, π/2]
        # Forward:  u = (φ/2π + 0.5)·W,   v = (-θ/π + 0.5)·H   (pixel centers, 0.5 offset)
        phi = np.arctan2(p_cam[:, 0], p_cam[:, 2])
        with np.errstate(invalid="ignore", divide="ignore"):
            theta = np.arcsin(np.clip(-p_cam[:, 1] / np.maximum(dist, 1e-9), -1.0, 1.0))

        u_f = (phi / (2.0 * np.pi) + 0.5) * W - 0.5
        v_f = (-theta / np.pi + 0.5) * H - 0.5

        # Nearest-neighbour sampling: wrap u, clamp v
        u_idx = np.mod(np.rint(u_f).astype(np.int64), W)
        v_idx = np.clip(np.rint(v_f).astype(np.int64), 0, H - 1)
        d_samp = depths[j][v_idx, u_idx]

        rel = np.abs(d_samp - dist) / np.maximum(dist, 1e-9)
        supports[:, j] = good & np.isfinite(d_samp) & (rel < eps)

    n_sup = supports.sum(axis=1)
    return n_sup >= int(min_supports)


def _apply_filters(out: dict, output_dir=None, *,
                   apply_basic: bool = True,
                   apply_consensus: bool = False,
                   max_depth=None, depth_grad=0.3,
                   outlier_neighbors=20, outlier_std=2.0,
                   voxel_size=None,
                   consensus_eps=0.05, consensus_min=2):
    """Run filters 1+2+4+5 (when apply_basic) and/or filter 6 (when apply_consensus).

    Returns (pcd, saved_path, keep_px):
        pcd        : open3d.geometry.PointCloud, the filtered cloud (None on failure)
        saved_path : path written to disk, or None if output_dir is None.
        keep_px    : (S, H, W) bool — per-pixel keep mask reflecting filters 1+2+6
                     (None on failure). Filters 4 and 5 are point-cloud-level and
                     do NOT contribute to this mask. Filter 5 (voxel) has no
                     per-pixel equivalent; filter 4 (outlier) is excluded because
                     after voxel-downsample, points no longer map 1:1 to pixels.

    When output_dir is provided, writes <output_dir>/ply_output/pointcloud_filtered.ply.
    Filter 6 now runs at per-pixel resolution (before flatten), so its mask flows
    into both keep_px and pointcloud_filtered.ply.
    """
    import open3d as o3d

    depth = out.get("depth")
    points = out.get("points")
    images = out.get("images")
    camera_poses = out.get("camera_poses")
    if depth is None or points is None:
        print("[filter] missing depth or points; skipping.")
        return None, None, None

    # ── per-pixel keep mask (always start from finite depth) ─────────────
    keep_px = np.isfinite(depth) & (depth > 0)
    print(f"[filter] starting from {int(keep_px.sum()):,} valid pixels.")

    if apply_basic:
        # Filter 1: far-depth cap
        if max_depth is None:
            valid_d = depth[keep_px]
            if valid_d.size == 0:
                print("[filter] no valid depths; aborting.")
                return None, None, None
            max_depth = float(np.percentile(valid_d, 98))
            print(f"[filter] auto --max-depth (p98) = {max_depth:.3f}")
        if max_depth > 0:
            before = int(keep_px.sum())
            keep_px &= (depth <= max_depth)
            print(f"[filter] depth cap ≤ {max_depth:.3f}: "
                  f"{before:,} → {int(keep_px.sum()):,} px")

        # Filter 2: depth-gradient
        if depth_grad and depth_grad > 0:
            before = int(keep_px.sum())
            keep_px &= _depth_gradient_keep_mask(depth, depth_grad)
            print(f"[filter] depth-gradient ≤ {depth_grad}: "
                  f"{before:,} → {int(keep_px.sum()):,} px")

    # ── Filter 6: per-pixel cross-frame consensus (before flatten) ───────
    if apply_consensus:
        if camera_poses is None:
            print("[filter6] consensus needs camera_poses; skipping.")
        else:
            S_, H_, W_ = depth.shape
            t0 = time.time()
            pts_flat = points.reshape(-1, 3)
            consensus_keep = _consensus_keep_mask(
                pts_flat, camera_poses, depth,
                eps=float(consensus_eps),
                min_supports=int(consensus_min),
            ).reshape(S_, H_, W_)
            before = int(keep_px.sum())
            keep_px &= consensus_keep
            print(f"[filter6] per-pixel consensus (eps={consensus_eps}, min={consensus_min}): "
                  f"{before:,} → {int(keep_px.sum()):,} px  ({time.time()-t0:.1f}s)")

    # ── flatten to point cloud ───────────────────────────────────────────
    xyz = points[keep_px]
    if images is not None and images.ndim == 4 and images.shape[-1] == 3:
        rgb = images[keep_px].astype(np.float32, copy=False)
        if rgb.max() <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
    finite = np.isfinite(xyz).all(axis=1)
    xyz, rgb = xyz[finite], rgb[finite]
    if len(xyz) == 0:
        print("[filter] empty after pixel-level filters; aborting.")
        return None, None, keep_px

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    print(f"[filter] base cloud: {len(pcd.points):,} points")

    if apply_basic:
        # Filter 5: voxel downsample (BEFORE outlier removal for speed)
        if voxel_size is None:
            pts = np.asarray(pcd.points)
            lo, hi = np.percentile(pts, 5, axis=0), np.percentile(pts, 95, axis=0)
            scene = float(np.linalg.norm(hi - lo))
            voxel_size = max(scene / 1000.0, 1e-4)
            print(f"[filter] auto --voxel-size = {voxel_size:.5f} "
                  f"(scene scale {scene:.3f})")
        if voxel_size > 0:
            pcd = pcd.voxel_down_sample(voxel_size)
            print(f"[filter] after voxel {voxel_size:.5f}: {len(pcd.points):,} points")

        # Filter 4: statistical outlier removal
        if outlier_std > 0 and outlier_neighbors > 0:
            pcd, _ = pcd.remove_statistical_outlier(
                nb_neighbors=int(outlier_neighbors), std_ratio=float(outlier_std))
            print(f"[filter] after outlier removal "
                  f"(k={outlier_neighbors}, σ={outlier_std}): {len(pcd.points):,} points")

    saved_path = None
    if output_dir is not None:
        saved_path = os.path.join(output_dir, "ply_output", "pointcloud_filtered.ply")
        os.makedirs(os.path.dirname(saved_path), exist_ok=True)
        o3d.io.write_point_cloud(saved_path, pcd)
        print(f"[filter] saved → {saved_path}")
    return pcd, saved_path, keep_px


def _load_pano_tensor(img_dir: str, names: list) -> torch.Tensor:
    """Load only the listed file names from img_dir, resized to 518×1036 RGB tensor."""
    to_tensor = transforms.ToTensor()
    tensors = []
    for i, n in enumerate(names):
        try:
            img = Image.open(os.path.join(img_dir, n)).convert("RGB")
            img = img.resize((_TARGET_W, _TARGET_H), Image.Resampling.LANCZOS)
            tensors.append(to_tensor(img))
            if i == 0 or i == len(names) - 1:
                print(f"  frame {i}: {n}")
        except Exception as e:
            print(f"  skip {n}: {e}")
    if not tensors:
        return torch.empty(0)
    stacked = torch.stack(tensors, dim=0)
    print(f"  tensor shape: {tuple(stacked.shape)}  (N, C, H, W)")
    return stacked


def run(input_path, output_dir, model, start=0, num_frames=0, interval=1,
        mask_dir=None, depth_colormap="turbo", use_log_scale=True,
        save_ply=True, save_glb=False, camera_scale=0.05,
        filter_enabled=False, max_depth=None, depth_grad=0.3,
        outlier_neighbors=20, outlier_std=2.0, voxel_size=None,
        filter_consensus=False, consensus_eps=0.05, consensus_min=2):
    device = next(model.parameters()).device
    os.makedirs(output_dir, exist_ok=True)

    img_dir, names = _resolve_input(input_path)

    if names is not None:
        # Directory of images: slice the sorted list BEFORE loading
        total = len(names)
        if start < 0 or start >= total:
            raise ValueError(f"--start {start} out of range (found {total} images).")
        selected = names[start:]
        if interval > 1:
            selected = selected[::interval]
        if num_frames > 0:
            selected = selected[:num_frames]
        if not selected:
            raise ValueError(f"Empty selection (start={start}, num={num_frames}, interval={interval}).")
        print(f"[PanoVGGT] {total} image(s) total; using {len(selected)} "
              f"(start={start}, num_frames={num_frames or 'all'}, interval={interval}).")
        imgs = _load_pano_tensor(img_dir, selected).to(device)
        names = selected
    else:
        # .mp4 video: load via existing helper, then slice tensor
        imgs = load_images_as_tensor(img_dir, interval=interval)
        if imgs.numel() == 0:
            raise ValueError(f"No frames decoded from {input_path}")
        if start > 0:
            imgs = imgs[start:]
        if num_frames > 0:
            imgs = imgs[:num_frames]
        imgs = imgs.to(device)
        names = [f"frame_{i:06d}.png" for i in range(imgs.shape[0])]

    if imgs.numel() == 0:
        raise ValueError(f"No frames to process after slicing.")

    out = forward_pass(imgs, model)

    mask_paths = _resolve_masks(mask_dir, names)
    _apply_masks(out, mask_paths)

    if out.get("depth") is not None:
        d = out["depth"]
        depth_dir = os.path.join(output_dir, "depth_visualization")
        out["depth_viz_paths"] = save_panorama_depth_visualizations(
            d, depth_dir, colormap=depth_colormap, use_log_scale=use_log_scale)
        print(f"[PanoVGGT] Saved depth visualisations → {depth_dir}")

        if out.get("images") is not None and out["images"].ndim == 4 and out["images"].shape[-1] == 3:
            cdir = os.path.join(output_dir, "depth_comparison")
            os.makedirs(cdir, exist_ok=True)
            comps = create_panorama_depth_comparison(
                out["images"], d, colormap=depth_colormap, use_log_scale=use_log_scale)
            for i, c in enumerate(comps):
                cv2.imwrite(os.path.join(cdir, f"comparison_{i:04d}.png"),
                            cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
            grid = create_panorama_depth_grid(
                out["images"], d, colormap=depth_colormap, use_log_scale=use_log_scale)
            cv2.imwrite(os.path.join(output_dir, "depth_comparison_grid.png"),
                        cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            print(f"[PanoVGGT] Saved depth comparisons      → {cdir}")

    if save_ply and "points" in out and "camera_poses" in out:
        ply_dir = os.path.join(output_dir, "ply_output")
        out["ply_files"] = save_pointcloud_and_cameras(
            out, ply_dir, camera_scale=camera_scale)
        save_cameras_as_colmap(
            out["camera_poses"], os.path.join(output_dir, "colmap_format"), names)
        print(f"[PanoVGGT] Saved point cloud + cameras   → {ply_dir}")

        if filter_enabled or filter_consensus:
            _apply_filters(
                out, output_dir,
                apply_basic=filter_enabled,
                apply_consensus=filter_consensus,
                max_depth=max_depth,
                depth_grad=depth_grad,
                outlier_neighbors=outlier_neighbors,
                outlier_std=outlier_std,
                voxel_size=voxel_size,
                consensus_eps=consensus_eps,
                consensus_min=consensus_min,
            )

    if save_glb and "points" in out and "camera_poses" in out:
        glb = os.path.join(output_dir, "scene.glb")
        predictions_to_glb(out, "All", True).export(file_obj=glb)
        print(f"[PanoVGGT] Saved GLB scene                → {glb}")

    saveable = {k: v for k, v in out.items()
                if k not in ("depth_viz_paths", "comparison_paths", "ply_files", "colmap_dir")}
    np.savez(os.path.join(output_dir, "predictions.npz"), **saveable)
    print(f"[PanoVGGT] Saved raw predictions          → {output_dir}/predictions.npz")

    torch.cuda.empty_cache(); gc.collect()
    return out


def parse_args():
    p = argparse.ArgumentParser(
        description="PanoVGGT — CLI panoramic 3D reconstruction.")
    p.add_argument("-i", "--input", required=True,
                   help="Folder of panoramic images (or .mp4 video).")
    p.add_argument("-o", "--output", required=True,
                   help="Output folder for predictions.")
    p.add_argument("--config", default="training/config/default.yaml")
    p.add_argument("--checkpoint", default="checkpoints/model.pt")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--start", "-s", type=int, default=0,
                   help="Start index in the sorted file list (0-based).")
    p.add_argument("--num-frames", "-n", type=int, default=0,
                   help="Number of frames to process after --start (0 = all remaining). "
                        "Use this to control GPU memory.")
    p.add_argument("--interval", type=int, default=1,
                   help="Keep every N-th image / video frame.")
    p.add_argument("--mask-dir", "-m", default=None,
                   help="Optional folder of per-frame masks (matched by stem; "
                        "trailing _mask/-mask suffix tolerated). Black pixels "
                        "(all channels == 0) are removed from depth/PLY/COLMAP.")
    p.add_argument("--colormap", default="turbo",
                   choices=["turbo","viridis","plasma","magma","inferno",
                            "jet","rainbow","coolwarm"])
    p.add_argument("--no-log-scale", action="store_true",
                   help="Disable logarithmic depth scaling.")
    p.add_argument("--no-ply", action="store_true",
                   help="Skip PLY point cloud + COLMAP camera export.")
    p.add_argument("--glb", action="store_true",
                   help="Also export a .glb scene.")
    p.add_argument("--camera-scale", type=float, default=0.05,
                   help="Camera frustum size relative to scene scale.")

    # ── post-process filtering ────────────────────────────────────────────
    p.add_argument("--filter", dest="filter_enabled", action="store_true",
                   help="Enable post-process noise filtering. Writes "
                        "ply_output/pointcloud_filtered.ply alongside the raw cloud.")
    p.add_argument("--max-depth", type=float, default=None,
                   help="Filter 1: drop points with radial depth above this. "
                        "Default: auto (98th percentile). Set 0 to disable.")
    p.add_argument("--depth-grad", type=float, default=0.3,
                   help="Filter 2: drop pixels where |∇log(depth)| exceeds this "
                        "(removes flying pixels at object edges). 0 disables.")
    p.add_argument("--outlier-neighbors", type=int, default=20,
                   help="Filter 4: kNN count for statistical outlier removal. "
                        "0 disables.")
    p.add_argument("--outlier-std", type=float, default=2.0,
                   help="Filter 4: std-ratio threshold for outlier removal. "
                        "0 disables.")
    p.add_argument("--voxel-size", type=float, default=None,
                   help="Filter 5: voxel-downsample size in scene units. "
                        "Default: auto (scene_scale / 1000). Set 0 to disable.")
    p.add_argument("--filter-consensus", dest="filter_consensus",
                   action="store_true",
                   help="Filter 6: cross-frame depth-consensus filter. Independent "
                        "of --filter; combine for the full 1+2+4+5+6 pipeline.")
    p.add_argument("--consensus-eps", type=float, default=0.05,
                   help="Filter 6: relative depth tolerance for cross-frame agreement "
                        "(default 0.05 = 5%%).")
    p.add_argument("--consensus-min", type=int, default=2,
                   help="Filter 6: minimum number of frames whose predicted depth "
                        "must agree with the point's distance (default 2).")
    return p.parse_args()


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Use --device cpu.")

    print("=" * 62)
    print("  PanoVGGT · CLI Inference")
    print("=" * 62)
    model = load_model(args.config, args.checkpoint, args.device)
    model.eval().to(args.device)
    print(f"[PanoVGGT] Model ready on {args.device}")
    print("=" * 62)

    run(
        input_path=args.input,
        output_dir=args.output,
        model=model,
        start=args.start,
        num_frames=args.num_frames,
        interval=args.interval,
        mask_dir=args.mask_dir,
        depth_colormap=args.colormap,
        use_log_scale=not args.no_log_scale,
        save_ply=not args.no_ply,
        save_glb=args.glb,
        camera_scale=args.camera_scale,
        filter_enabled=args.filter_enabled,
        max_depth=args.max_depth,
        depth_grad=args.depth_grad,
        outlier_neighbors=args.outlier_neighbors,
        outlier_std=args.outlier_std,
        voxel_size=args.voxel_size,
        filter_consensus=args.filter_consensus,
        consensus_eps=args.consensus_eps,
        consensus_min=args.consensus_min,
    )
    print("=" * 62)
    print(f"  Done. Results in: {args.output}")
    print("=" * 62)


if __name__ == "__main__":
    main()
