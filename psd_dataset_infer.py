import os
import json
import numpy as np
from skimage.io import imsave
from skimage.io import imread
from dataset_utils import get_image_mask_pairs, read_image, read_mask, analyze_mask
from model_infer import run_inference
from eval_utils import eval_instance_iou
import random

from prompt_viz_utils import save_prompt_json, draw_prompts_on_image
from datetime import datetime

from semantic_eval_utils import SemanticPalette, rgb_mask_to_class_ids, mean_iou_ignore_mask, pred_instances_to_binary
from log_utils import get_run_logger


def build_mask_prompts_from_gt(mask: np.ndarray, instances):
    """Build per-instance mask prompts from the GT mask using each instance bbox."""
    mask_prompts_local = []
    for inst in instances:
        minr, minc, maxr, maxc = inst['box']
        inst_mask = np.zeros_like(mask, dtype=np.uint8)
        inst_mask[minr:maxr, minc:maxc] = mask[minr:maxr, minc:maxc]
        mask_prompts_local.append(inst_mask)
    return mask_prompts_local


# ====== 配置参数 ======
IMG_DIR = '../RGBLdatasetM/processed_dataset/val/im'  # 图片目录
MASK_DIR = '../RGBLdatasetM/processed_dataset/val/gt'  # mask目录（用于生成 prompts 或旧评估）
MASK_SOURCE_DIR = '../RGBLdatasetM/processed_dataset/val/mask_source'  # 4语义真值目录（用于 mIoU，忽略白色边缘）
MODEL_TYPE = 'hqsam'  # 'hqsam' | 'hqsam_light' | 'sam'
CHECKPOINT_PATH = './pretrained_checkpoint/sam_hq_vit_l.pth'
DEVICE = 'cuda'

# Save results into a unique per-run folder to avoid overwriting.
SAVE_ROOT_DIR = './infer_results'
RUN_ID = datetime.now().strftime('%Y%m%d_%H%M%S')
SAVE_DIR = str(os.path.join(SAVE_ROOT_DIR, RUN_ID))
os.makedirs(SAVE_DIR, exist_ok=True)
logger = get_run_logger(SAVE_DIR, filename="run.log")
logger(f"Saving results to: {SAVE_DIR}")

# +++ new: prompt export/visualization switches +++
SAVE_PROMPTS_JSON = True
SAVE_PROMPT_VIZ = True  # saves *_prompt.png with boxes & points

# +++ A/B test switches +++
USE_POINT_PROMPT = True
USE_BOX_PROMPT = True
USE_MASK_PROMPT = False  # True

# If USE_MASK_PROMPT is True, choose which source to use.
# For now we only support GT-from-MASK_DIR in this script.
USE_GT_AS_MASK_PROMPT = True

logger(f"IMG_DIR={IMG_DIR}")
logger(f"MASK_DIR={MASK_DIR}")
logger(f"MASK_SOURCE_DIR={MASK_SOURCE_DIR}")
logger(f"MODEL_TYPE={MODEL_TYPE}")
logger(f"CHECKPOINT_PATH={CHECKPOINT_PATH}")
logger(f"DEVICE={DEVICE}")
logger(f"AB_SWITCHES: point={USE_POINT_PROMPT}, box={USE_BOX_PROMPT}, mask={USE_MASK_PROMPT} (gt_mask_prompt={USE_GT_AS_MASK_PROMPT})")

# ====== 主流程 ======
pairs = get_image_mask_pairs(IMG_DIR, MASK_DIR, img_ext='.jpg', mask_ext='.png')
logger(f"Found {len(pairs)} image-mask pairs.")

# Semantic eval palette: black=background(0), red/blue=foreground(1), white=ignore
SEMANTIC_PALETTE = SemanticPalette(
    ignore_color=(255, 255, 255),
    class_colors={
        0: (0, 0, 0),
        1: (255, 0, 0),
        2: (0, 0, 255),
    },
)

ious = []
semantic_ious = []
num_missing_semantic = 0
num_size_mismatch = 0
num_skipped_no_instances = 0

per_image = []

for img_path, mask_path in pairs:
    image = read_image(img_path)
    mask = read_mask(mask_path)

    # Load semantic GT from mask_source (same filename as gt mask)
    sem_path = os.path.join(MASK_SOURCE_DIR, os.path.basename(mask_path))
    if not os.path.exists(sem_path):
        num_missing_semantic += 1
        logger(f"[WARN] missing mask_source: {sem_path}")
        continue

    sem_rgb = imread(sem_path)
    if sem_rgb.shape[0] != mask.shape[0] or sem_rgb.shape[1] != mask.shape[1]:
        num_size_mismatch += 1
        logger(f"[WARN] size mismatch: gt_mask={mask.shape} mask_source={sem_rgb.shape} for {sem_path}")
        # Skip to avoid invalid metric.
        continue

    sem_ids, sem_valid = rgb_mask_to_class_ids(sem_rgb, palette=SEMANTIC_PALETTE)
    # Merge red+blue as foreground(1) for binary IoU
    sem_bin = ((sem_ids == 1) | (sem_ids == 2)).astype(np.int32)

    instances = analyze_mask(mask)
    if not instances:
        num_skipped_no_instances += 1
        logger(f"[WARN] no valid instances in gt mask, skipping: {mask_path}")
        continue
    points = [inst['point'] for inst in instances]
    boxes = [inst['box'] for inst in instances]

    base_name = os.path.basename(img_path).rsplit('.', 1)[0]

    if SAVE_PROMPTS_JSON:
        save_prompt_json(
            out_path=os.path.join(SAVE_DIR, f"{base_name}_prompts.json"),
            img_path=img_path,
            mask_path=mask_path,
            points_yx=points,
            boxes_yxyx=boxes,
        )

    if SAVE_PROMPT_VIZ:
        prompt_img = draw_prompts_on_image(image, points, boxes)
        imsave(str(os.path.join(SAVE_DIR, f"{base_name}_prompt.png")), prompt_img)

    mask_prompt_list = build_mask_prompts_from_gt(mask, instances) if (USE_MASK_PROMPT and USE_GT_AS_MASK_PROMPT) else None

    pred_mask = run_inference(
        MODEL_TYPE,
        image,
        points,
        boxes,
        mask_prompts=mask_prompt_list,
        checkpoint_path=CHECKPOINT_PATH,
        device=DEVICE,
        mask_prompts_are_prob=False,
        use_point_prompt=USE_POINT_PROMPT,
        use_box_prompt=USE_BOX_PROMPT,
    )
    # 生成高区分度色板
    num_inst = len(np.unique(pred_mask)) - (1 if 0 in np.unique(pred_mask) else 0)
    # 使用tab20色板，打乱顺序
    import matplotlib.pyplot as plt

    color_map = [tuple((np.array(c[:3]) * 255).astype(np.uint8)) for c in plt.get_cmap('tab20').colors]
    random.shuffle(color_map)
    color_map = color_map[:num_inst]
    # 生成彩色mask
    out_mask = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
    inst_ids = [i for i in np.unique(pred_mask) if i != 0]
    for idx, inst_id in enumerate(inst_ids):
        out_mask[pred_mask == inst_id] = color_map[idx % len(color_map)]
    # 叠加到原图
    alpha = 0.5
    img_u8 = image
    if img_u8.dtype != np.uint8:
        img_u8 = np.clip(img_u8, 0, 255).astype(np.uint8)
    overlay = (img_u8.astype(np.float32) * (1 - alpha) + out_mask.astype(np.float32) * alpha).astype(np.uint8)
    out_name = str(os.path.basename(img_path).replace('.jpg', '_overlay.png'))
    out_path = os.path.join(SAVE_DIR, out_name)
    imsave(str(out_path), overlay)

    # 评估IoU（实例 IoU，基于原二值 gt mask）
    mean_iou, _, _ = eval_instance_iou(pred_mask, mask)
    ious.append(mean_iou)

    # 语义 mIoU（忽略白色边缘）：二分类(背景/前景)
    pred_bin = pred_instances_to_binary(pred_mask)
    sem_miou = mean_iou_ignore_mask(pred_bin, sem_bin, sem_valid, num_classes=2)
    semantic_ious.append(sem_miou)

    per_image.append({
        "image": img_path,
        "gt_mask": mask_path,
        "mask_source": sem_path,
        "inst_iou": float(mean_iou),
        "sem_miou_ignore_white": float(sem_miou),
        "num_instances": int(len(instances)),
    })

    logger(f"{img_path}: inst_IoU={mean_iou:.3f}, sem_mIoU(ignore_white)={sem_miou:.3f}")

summary = {
    "num_pairs": int(len(pairs)),
    "num_evaluated": int(len(per_image)),
    "num_missing_mask_source": int(num_missing_semantic),
    "num_size_mismatch": int(num_size_mismatch),
    "num_skipped_no_instances": int(num_skipped_no_instances),
    "mean_inst_iou": float(np.mean(ious)) if ious else None,
    "mean_sem_miou_ignore_white": float(np.mean(semantic_ious)) if semantic_ious else None,
    "save_dir": SAVE_DIR,
    "run_id": RUN_ID,
    "ab_switches": {
        "use_point_prompt": bool(USE_POINT_PROMPT),
        "use_box_prompt": bool(USE_BOX_PROMPT),
        "use_mask_prompt": bool(USE_MASK_PROMPT),
        "use_gt_as_mask_prompt": bool(USE_GT_AS_MASK_PROMPT),
    },
}

from pathlib import Path
(Path(SAVE_DIR) / 'metrics.json').write_text(
    json.dumps({"summary": summary, "per_image": per_image}, ensure_ascii=False, indent=2),
    encoding='utf-8'
)

logger(f"Summary: evaluated={summary['num_evaluated']}/{summary['num_pairs']} | "
       f"mean_inst_iou={summary['mean_inst_iou']} | mean_sem_miou_ignore_white={summary['mean_sem_miou_ignore_white']}")

if ious:
    print(f'Overall mean IoU: {np.mean(ious):.3f}')
else:
    print('No valid IoU computed. Please check your dataset and mask files.')

if semantic_ious:
    print(f"Overall semantic mIoU (ignore white): {float(np.mean(semantic_ious)):.3f}")
