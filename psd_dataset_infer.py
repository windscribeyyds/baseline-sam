import os
import numpy as np
from skimage.io import imsave
from dataset_utils import get_image_mask_pairs, read_image, read_mask, analyze_mask
from model_infer import run_inference
from eval_utils import eval_instance_iou
import random

# +++ new +++
from prompt_viz_utils import save_prompt_json, draw_prompts_on_image

# +++ new +++
from datetime import datetime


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
MASK_DIR = '../RGBLdatasetM/processed_dataset/val/gt'  # mask目录
MODEL_TYPE = 'hqsam'  # 'hqsam' | 'hqsam_light' | 'sam'
CHECKPOINT_PATH = './pretrained_checkpoint/sam_hq_vit_l.pth'
DEVICE = 'cuda'

# Save results into a unique per-run folder to avoid overwriting.
SAVE_ROOT_DIR = './infer_results'
RUN_ID = datetime.now().strftime('%Y%m%d_%H%M%S')
SAVE_DIR = str(os.path.join(SAVE_ROOT_DIR, RUN_ID))
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"Saving results to: {SAVE_DIR}")

# +++ new: prompt export/visualization switches +++
SAVE_PROMPTS_JSON = True
SAVE_PROMPT_VIZ = True  # saves *_prompt.png with boxes & points

# +++ A/B test switches +++
USE_POINT_PROMPT = False  # True
USE_BOX_PROMPT = False  # True
USE_MASK_PROMPT = True

# If USE_MASK_PROMPT is True, choose which source to use.
# For now we only support GT-from-MASK_DIR in this script.
USE_GT_AS_MASK_PROMPT = True

# ====== 主流程 ======
pairs = get_image_mask_pairs(IMG_DIR, MASK_DIR, img_ext='.jpg', mask_ext='.png')
print(f"Found {len(pairs)} image-mask pairs.")
ious = []
for img_path, mask_path in pairs:
    image = read_image(img_path)
    mask = read_mask(mask_path)
    instances = analyze_mask(mask)
    if not instances:
        print(f"Warning: No valid instances found in mask {mask_path}")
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

    mask_prompts_for_instances = None
    if USE_MASK_PROMPT and USE_GT_AS_MASK_PROMPT:
        mask_prompts_for_instances = build_mask_prompts_from_gt(mask, instances)

    pred_mask = run_inference(
        MODEL_TYPE,
        image,
        points,
        boxes,
        mask_prompts=mask_prompts_for_instances,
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

    # 评估IoU
    mean_iou, _, _ = eval_instance_iou(pred_mask, mask)
    ious.append(mean_iou)
    print(f'{img_path}: IoU={mean_iou:.3f}')
if ious:
    print(f'Overall mean IoU: {np.mean(ious):.3f}')
else:
    print('No valid IoU computed. Please check your dataset and mask files.')
