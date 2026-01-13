import os
import numpy as np
from skimage.io import imsave
from dataset_utils import get_image_mask_pairs, read_image, read_mask, analyze_mask
from model_infer import run_inference
from eval_utils import eval_instance_iou
from skimage.color import label2rgb
import random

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
    pred_mask = run_inference(MODEL_TYPE, image, points, boxes, checkpoint_path=CHECKPOINT_PATH, device=DEVICE)
    # 生成高区分度色板
    num_inst = len(np.unique(pred_mask)) - (1 if 0 in np.unique(pred_mask) else 0)
    # 使用tab20色板，打乱顺序
    import matplotlib.pyplot as plt
    color_map = [tuple((np.array(c[:3])*255).astype(np.uint8)) for c in plt.get_cmap('tab20').colors]
    random.shuffle(color_map)
    color_map = color_map[:num_inst]
    # 生成彩色mask
    out_mask = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
    inst_ids = [i for i in np.unique(pred_mask) if i != 0]
    for idx, inst_id in enumerate(inst_ids):
        out_mask[pred_mask == inst_id] = color_map[idx % len(color_map)]
    # 叠加到原图
    alpha = 0.5
    overlay = (image * (1-alpha) + out_mask * alpha).astype(np.uint8)
    out_name = os.path.basename(img_path).replace('.jpg', '_overlay.png')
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
