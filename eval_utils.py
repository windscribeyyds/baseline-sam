import numpy as np
from scipy.optimize import linear_sum_assignment

def compute_iou(mask1, mask2):
    """
    计算两个二值mask的IoU
    """
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return intersection / union


def eval_instance_iou(pred_mask, gt_mask):
    """
    pred_mask, gt_mask: (H, W), 每个实例不同整数值，0为背景
    返回: mean IoU, iou_matrix, 匹配对
    """
    pred_ids = np.unique(pred_mask)
    gt_ids = np.unique(gt_mask)
    pred_ids = pred_ids[pred_ids != 0]
    gt_ids = gt_ids[gt_ids != 0]
    iou_matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float32)
    for i, gt_id in enumerate(gt_ids):
        gt_bin = (gt_mask == gt_id)
        for j, pred_id in enumerate(pred_ids):
            pred_bin = (pred_mask == pred_id)
            iou_matrix[i, j] = compute_iou(pred_bin, gt_bin)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)  # 最大IoU匹配
    matched_ious = iou_matrix[row_ind, col_ind]
    mean_iou = matched_ious.mean() if len(matched_ious) > 0 else 0.0
    return mean_iou, iou_matrix, list(zip(row_ind, col_ind))

