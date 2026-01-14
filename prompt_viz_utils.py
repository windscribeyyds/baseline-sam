import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def _to_serializable(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    if isinstance(x, (tuple, list)):
        return [_to_serializable(v) for v in x]
    if isinstance(x, dict):
        return {k: _to_serializable(v) for k, v in x.items()}
    return x


def save_prompt_json(
    out_path: str,
    img_path: str,
    mask_path: str,
    points_yx: Sequence[Tuple[int, int]],
    boxes_yxyx: Sequence[Tuple[int, int, int, int]],
) -> None:
    """Save prompts for one image.

    Notes:
      - points are stored in both (y, x) and (x, y) for debugging.
      - boxes are stored as (minr, minc, maxr, maxc) and (x1, y1, x2, y2).
    """

    points_yx = list(map(lambda p: (int(p[0]), int(p[1])), points_yx))
    boxes_yxyx = list(map(lambda b: (int(b[0]), int(b[1]), int(b[2]), int(b[3])), boxes_yxyx))

    payload: Dict[str, Any] = {
        "image_path": img_path,
        "mask_path": mask_path,
        "points_yx": points_yx,
        "points_xy": [(x, y) for (y, x) in points_yx],
        "boxes_yxyx": boxes_yxyx,
        "boxes_xyxy": [(c1, r1, c2, r2) for (r1, c1, r2, c2) in boxes_yxyx],
        "num_instances": len(points_yx),
    }

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(_to_serializable(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def draw_prompts_on_image(
    image: np.ndarray,
    points_yx: Sequence[Tuple[int, int]],
    boxes_yxyx: Sequence[Tuple[int, int, int, int]],
    point_radius: int = 4,
    thickness: int = 2,
) -> np.ndarray:
    """Draw boxes + (numbered) points on image (expects HWC uint8).

    Returns a copy.
    """
    import cv2

    if image.dtype != np.uint8:
        # best-effort normalization; caller should ideally give uint8 already
        img = np.clip(image, 0, 255).astype(np.uint8)
    else:
        img = image.copy()

    # Use a high-contrast palette
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (255, 127, 0),
        (127, 0, 255),
        (0, 127, 255),
        (127, 255, 0),
    ]

    for i, (pt, box) in enumerate(zip(points_yx, boxes_yxyx)):
        color = palette[i % len(palette)]

        y, x = int(pt[0]), int(pt[1])
        r1, c1, r2, c2 = map(int, box)

        # box is yxyx but SAM expects xyxy; for visualization we draw in image coords
        cv2.rectangle(img, (c1, r1), (c2, r2), color, thickness)

        cv2.circle(img, (x, y), point_radius, color, -1)
        cv2.putText(
            img,
            str(i + 1),
            (x + point_radius + 2, y - point_radius - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return img

