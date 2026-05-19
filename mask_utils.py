import logging
from pathlib import Path

from typing import cast

import cv2  # type: ignore[import-not-found]
import numpy as np

logger = logging.getLogger(__name__)


def get_ignore_mask_ids(segmentations_folder: Path) -> list:
    """
    Get the ids of the mask classes to be ignored.

    Args:
        segmentations_folder: The path to the segmentations folder.
    """
    # Lazy import to avoid a colmap_interface -> mask_utils -> utils -> colmap_interface cycle.
    try:
        from . import utils
    except ImportError:  # Allow running as a script: python src/ml_utils/register_to_colmap.py
        import utils  # type: ignore[import-not-found,no-redef]

    mask_report_path = segmentations_folder / "mask_report.json"
    logger.info("Reading mask report from %s", mask_report_path)
    if mask_report_path.exists():
        mask_report = utils.load_json(mask_report_path)
        model_ids = mask_report.get("all_classes", {}) if mask_report is not None else {}
        ignore_labels = ["tree", "sky", "person", "car", "camera_holder"]
        ignore_ids = [model_ids[label] for label in ignore_labels if label in model_ids]
        logger.info("Ignoring mask ids: %s", ignore_ids)
        return ignore_ids
    else:
        logger.warning("No mask report file found")
        return []


def get_resized_binary_mask(filepath: Path, ignore_ids: list, target_size: int = 1024) -> np.ndarray | None:
    """
    Convert a single segmentation mask to a binary mask and resize it to the target size.

    Args:
        filepath: The path to the segmentation mask.
        ignore_ids: A list of ids to ignore in the segmentation mask.
        target_size: The target size of the binary mask.

    Returns:
        The resized binary mask.
    """

    mask = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        logger.warning("Could not read segmentation file: %s", filepath)
        return None

    binary_mask = np.ones_like(mask, dtype=np.uint8) * 255

    for ignore_id in ignore_ids:
        binary_mask[mask == ignore_id] = 0

    max_dim = max(mask.shape[0], mask.shape[1])
    target_width = int(target_size * mask.shape[1] / max_dim)
    target_height = int(target_size * mask.shape[0] / max_dim)

    binary_mask = cv2.resize(binary_mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST).astype(
        np.uint8, copy=False
    )

    return cast(np.ndarray, binary_mask)
