import numpy as np
import torch
import cv2
import os
from segment_anything import sam_model_registry, SamPredictor
from segment_anything import sam_model_registry_baseline


def load_predictor(model_type, checkpoint_path, device='cuda'):
    """
    加载模型和predictor
    model_type: 'hqsam' | 'hqsam_light' | 'sam'
    """
    if model_type == 'hqsam':
        model_name = 'vit_l'
        sam = sam_model_registry[model_name](checkpoint=checkpoint_path)
    elif model_type == 'hqsam_light':
        model_name = 'vit_tiny'
        sam = sam_model_registry[model_name](checkpoint=checkpoint_path)
    elif model_type == 'sam':
        model_name = 'vit_l'
        sam = sam_model_registry_baseline[model_name](checkpoint=checkpoint_path)
    else:
        raise ValueError(f'Unknown model_type: {model_type}')
    sam.to(device)
    predictor = SamPredictor(sam)
    return predictor


def run_inference(model_type, image, points, boxes, checkpoint_path=None, device='cuda'):
    """
    统一接口，调用三种模型的推理。
    image: np.ndarray (H, W, 3)
    points: [(y, x), ...]
    boxes: [(minr, minc, maxr, maxc), ...]
    返回: mask_pred (H, W), 每个实例不同整数值

    注意：SamPredictor 里 point_coords 需要 (X, Y)，box 需要 XYXY。
    """
    predictor = load_predictor(model_type, checkpoint_path, device)
    predictor.set_image(image)
    masks_list = []
    # 多实例：每个实例单独推理
    for i in range(len(points)):
        y, x = points[i]
        input_point = np.array([[x, y]], dtype=np.float32)  # (x, y)
        input_label = np.ones(input_point.shape[0], dtype=np.int32)
        input_box = None
        if boxes is not None and len(boxes) > i and boxes[i] is not None:
            minr, minc, maxr, maxc = boxes[i]
            input_box = np.array([minc, minr, maxc, maxr], dtype=np.float32)  # (x1, y1, x2, y2)
        masks, scores, logits = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            box=input_box,
            multimask_output=False,
            hq_token_only=(model_type != 'sam'),
        )
        mask = masks[0]
        masks_list.append(mask)
    # 合成单一mask
    mask_out = np.zeros(masks_list[0].shape, dtype=np.uint8)
    for idx, mask in enumerate(masks_list):
        mask_out[mask > 0] = idx + 1
    return mask_out
