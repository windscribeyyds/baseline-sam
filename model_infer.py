import numpy as np
from skimage.transform import resize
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


def _prepare_mask_input(
    predictor: SamPredictor,
    mask: np.ndarray,
    *,
    assume_probabilistic: bool = False,
    eps: float = 1e-4,
) -> np.ndarray:
    """Prepare SAM mask_input from an external mask.

    SAM expects a low-res *logits* mask with shape 1xHxW (typically 256x256).

    Args:
      predictor: initialized predictor (image does not need to be set yet).
      mask: HxW or HxWxC mask. Can be uint8 (0..255) or float (0..1 or 0..255).
      assume_probabilistic: if True, treat float mask as probabilities in [0,1].
      eps: clamp probability to [eps, 1-eps] before logit.

    Returns:
      np.ndarray of shape (1, mask_h, mask_w) float32 logits.
    """

    if mask is None:
        return None

    if mask.ndim == 3:
        mask = mask[..., 0]

    # Convert to float probability in [0, 1]
    m = mask
    if m.dtype == np.uint8:
        p = m.astype(np.float32) / 255.0
    else:
        p = m.astype(np.float32)
        if not assume_probabilistic:
            # Heuristic: if values look like 0..255, scale down
            if np.nanmax(p) > 1.5:
                p = p / 255.0
    p = np.clip(p, 0.0, 1.0)

    # Resize to prompt_encoder.mask_input_size (typically 256x256)
    target_h, target_w = predictor.model.prompt_encoder.mask_input_size
    if (p.shape[0], p.shape[1]) != (target_h, target_w):
        # skimage resize uses (H, W)
        p = resize(p, (target_h, target_w), order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)

    # Convert prob -> logit (avoid inf)
    p = np.clip(p, eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p)).astype(np.float32)

    # shape: 1xHxW
    return logit[None, :, :]


def run_inference(
    model_type,
    image,
    points,
    boxes,
    *,
    mask_prompts=None,
    checkpoint_path=None,
    device='cuda',
    mask_prompts_are_prob: bool = False,
    use_point_prompt: bool = True,
    use_box_prompt: bool = True,
):
    """
    统一接口，调用三种模型的推理。
    image: np.ndarray (H, W, 3)
    points: [(y, x), ...]
    boxes: [(minr, minc, maxr, maxc), ...]
    mask_prompts: Optional[list[np.ndarray]]; each is an external mask for one instance.
      Each mask can be HxW (same as image) or any size; will be resized to 256x256.

    use_point_prompt: whether to use point prompts.
    use_box_prompt: whether to use box prompts.

    返回: mask_pred (H, W), 每个实例不同整数值

    注意：SamPredictor 里 point_coords 需要 (X, Y)，box 需要 XYXY。
    """
    predictor = load_predictor(model_type, checkpoint_path, device)
    predictor.set_image(image)
    masks_list = []

    if mask_prompts is not None and len(mask_prompts) != len(points):
        raise ValueError(
            f"mask_prompts length ({len(mask_prompts)}) must match points length ({len(points)})"
        )

    # 多实例：每个实例单独推理
    for i in range(len(points)):
        # point prompt
        input_point = None
        input_label = None
        if use_point_prompt:
            y, x = points[i]
            input_point = np.array([[x, y]], dtype=np.float32)  # (x, y)
            input_label = np.ones(input_point.shape[0], dtype=np.int32)

        # box prompt
        input_box = None
        if use_box_prompt and boxes is not None and len(boxes) > i and boxes[i] is not None:
            minr, minc, maxr, maxc = boxes[i]
            input_box = np.array([minc, minr, maxc, maxr], dtype=np.float32)  # (x1, y1, x2, y2)

        # mask prompt
        mask_input = None
        if mask_prompts is not None:
            mask_input = _prepare_mask_input(
                predictor,
                mask_prompts[i],
                assume_probabilistic=mask_prompts_are_prob,
            )

        masks, scores, logits = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            box=input_box,
            mask_input=mask_input,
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
