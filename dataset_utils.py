import os
import numpy as np
from skimage import measure
from skimage.io import imread


def get_image_mask_pairs(img_dir, mask_dir, img_ext='.png', mask_ext='_mask.png'):
    """
    遍历图片和mask路径，返回[(img_path, mask_path), ...]
    """
    pairs = []
    for fname in os.listdir(img_dir):
        if fname.endswith(img_ext):
            img_path = os.path.join(img_dir, fname)
            mask_name = fname.replace(img_ext, mask_ext)
            mask_path = os.path.join(mask_dir, mask_name)
            if os.path.exists(mask_path):
                pairs.append((img_path, mask_path))
    return pairs


def analyze_mask(mask):
    """
    连通域分析，返回每个实例的点(质心)和框提示
    mask: 单通道，0为背景，255为实例
    返回: [ {'label': i, 'point': (y, x), 'box': (minr, minc, maxr, maxc)} ]
    """
    labeled = measure.label(mask, connectivity=1, background=0)
    props = measure.regionprops(labeled)
    results = []
    for prop in props:
        # 只考虑面积较大的实例，过滤噪声
        if prop.area < 10:
            continue
        y, x = prop.centroid
        minr, minc, maxr, maxc = prop.bbox
        results.append({
            'label': prop.label,
            'point': (int(y), int(x)),
            'box': (int(minr), int(minc), int(maxr), int(maxc))
        })
    return results


def read_mask(mask_path):
    mask = imread(mask_path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 127).astype(np.uint8) * 255
    return mask


def read_image(img_path):
    return imread(img_path)

