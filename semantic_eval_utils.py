from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class SemanticPalette:
    """Defines how an RGB semantic mask should be interpreted.

    - ignore_color: pixels with this exact RGB value will be ignored in IoU.
    - class_colors: mapping from class_id -> RGB color.

    Notes:
      * Colors are compared by exact match.
      * You can assign multiple colors to the same class by setting them equal after mapping.
    """

    ignore_color: Tuple[int, int, int]
    class_colors: Dict[int, Tuple[int, int, int]]


def rgb_mask_to_class_ids(
    rgb: np.ndarray,
    *,
    palette: SemanticPalette,
    unknown_to_ignore: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an RGB semantic mask to class_id map + valid mask.

    Returns:
      class_ids: int32 array (H, W) where each pixel is a class id.
      valid: bool array (H, W) where True means participate in metrics.

    If unknown_to_ignore is True, any color that is neither ignore_color nor in class_colors is ignored.
    """

    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"Expected RGB image HxWx3, got shape {rgb.shape}")

    rgb3 = rgb[..., :3].astype(np.uint8)

    valid = np.ones(rgb3.shape[:2], dtype=bool)

    # Ignore color
    ign = np.array(palette.ignore_color, dtype=np.uint8)
    ignore_mask = np.all(rgb3 == ign[None, None, :], axis=-1)
    valid[ignore_mask] = False

    class_ids = np.zeros(rgb3.shape[:2], dtype=np.int32)
    matched_any = np.zeros(rgb3.shape[:2], dtype=bool)

    for cls_id, color in palette.class_colors.items():
        c = np.array(color, dtype=np.uint8)
        m = np.all(rgb3 == c[None, None, :], axis=-1)
        class_ids[m] = int(cls_id)
        matched_any |= m

    if unknown_to_ignore:
        valid &= matched_any | (~matched_any & ~valid)  # keep current valid where matched, drop unknowns
        # Explanation: valid was already False for ignore_mask. For remaining pixels, only keep those matched.
        valid = valid & matched_any

    return class_ids, valid


def mean_iou_ignore_mask(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    *,
    num_classes: int,
    ignore_empty_union: bool = True,
) -> float:
    """Compute mean IoU over classes [0..num_classes-1] with an ignore mask.

    - pred, gt: int arrays (H, W)
    - valid: bool (H, W) where False pixels are ignored

    If ignore_empty_union is True, classes with union==0 are skipped.
    """

    if pred.shape != gt.shape or pred.shape != valid.shape:
        raise ValueError("pred/gt/valid must have the same shape")

    ious = []
    for cls in range(num_classes):
        p = (pred == cls) & valid
        g = (gt == cls) & valid
        inter = np.logical_and(p, g).sum()
        union = np.logical_or(p, g).sum()
        if union == 0:
            if ignore_empty_union:
                continue
            ious.append(0.0)
        else:
            ious.append(float(inter) / float(union))

    return float(np.mean(ious)) if ious else 0.0


def pred_instances_to_binary(pred_mask: np.ndarray) -> np.ndarray:
    """Convert an instance-labeled mask (0 background, 1..N instances) to binary foreground/background."""
    return (pred_mask > 0).astype(np.int32)
