import os
import numpy as np
from skimage.io import imsave
from dataset_utils import get_image_mask_pairs, read_image, read_mask, analyze_mask
from model_infer import run_inference
from eval_utils import eval_instance_iou

# ====== 配置参数 ======
IMG_DIR = '../RGBLdatasetM/processed_dataset/val/im'  # 图片目录
MASK_DIR = '../RGBLdatasetM/processed_dataset/val/gt'  # mask目录
MODEL_TYPE = 'hqsam'  # 'hqsam' | 'hqsam_light' | 'sam'
CHECKPOINT_PATH = './pretrained_checkpoint/sam_hq_vit_l.pth'
DEVICE = 'cuda'
SAVE_DIR = './infer_results'  # 推理结果保存目录

os.makedirs(SAVE_DIR, exist_ok=True)

# ====== 主流程 ======
pairs = get_image_mask_pairs(IMG_DIR, MASK_DIR, img_ext='.jpg', mask_ext='.png')
print(f"Found {len(pairs)} image-mask pairs.")  # 新增：打印配对数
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
    pred_mask = run_inference(MODEL_TYPE, image, points, boxes, checkpoint_path=CHECKPOINT_PATH, device=DEVICE)
    # 保存彩色mask
    out_mask = np.zeros_like(pred_mask, dtype=np.uint8)
    for i, inst in enumerate(np.unique(pred_mask)):
        if inst == 0:
            continue
        out_mask[pred_mask == inst] = 10 + i * 20  # 简单上色
    out_name = os.path.basename(img_path).replace('.png', '_pred.png')
    out_path = os.path.join(SAVE_DIR, out_name)
    imsave(str(out_path), out_mask)
    # 评估IoU
    mean_iou, _, _ = eval_instance_iou(pred_mask, mask)
    ious.append(mean_iou)
    print(f'{img_path}: IoU={mean_iou:.3f}')
if ious:
    print(f'Overall mean IoU: {np.mean(ious):.3f}')
else:
    print('No valid IoU computed. Please check your dataset and mask files.')
