import torch
import torch.nn as nn   
from gmflow.geometry import *
import kornia
import kornia.filters.canny as canny
from kornia import morphology
from depth_model.depth_anything_v2.util.transform import ssim

def std_normalize(depth, eps=1e-5):
    """
    Per-image standardization used by distillation losses.
    depth: (B, H, W) or (B, 1, H, W)
    """
    squeeze_c = False
    if depth.ndim == 4:
        depth = depth.squeeze(1)
        squeeze_c = True

    mean = depth.mean(dim=(1, 2), keepdim=True)
    var = depth.var(dim=(1, 2), keepdim=True, unbiased=False)
    depth = (depth - mean) / torch.sqrt(var + eps)

    if squeeze_c:
        depth = depth.unsqueeze(1)
    return depth

def normalize_depth_batch(depth, eps=1e-6, q_low=0.01, q_high=0.99, detach_quantile=True):
    """
    Robust per-image percentile normalization for mask/edge extraction.
    depth: (B, H, W) or (B, 1, H, W)
    """
    squeeze_c = False
    if depth.ndim == 4:
        depth = depth.squeeze(1)
        squeeze_c = True

    b = depth.shape[0]
    flat_src = depth.detach() if detach_quantile else depth
    flat = flat_src.view(b, -1).float()

    low = torch.quantile(flat, q_low, dim=1, keepdim=True).view(b, 1, 1).to(depth.dtype)
    high = torch.quantile(flat, q_high, dim=1, keepdim=True).view(b, 1, 1).to(depth.dtype)
    scale = (high - low).clamp_min(eps)

    depth = (depth - low) / scale
    depth = depth.clamp(0.0, 1.0)

    if squeeze_c:
        depth = depth.unsqueeze(1)
    return depth

def background_region_mask(depth_teach, bg_diff_th=0.4, edge_kernel=5, depth_kernel=7):
    """
    Build foreground/background edge masks from teacher depth.
    Returns:
      foreground_small: (B, H, W)
      background_large: (B, H, W)
      depth_edges:      (B, H, W)
    """
    depth_01 = normalize_depth_batch(depth_teach)

    if depth_01.ndim == 3:
        depth_01 = depth_01.unsqueeze(1)
    _, edges = canny(depth_01)
    depth_edges = (edges > 0.5).float().squeeze(1)

    if depth_01.ndim == 4:
        depth_01 = depth_01.squeeze(1)

    edge_kernel_tensor = torch.ones(edge_kernel, edge_kernel, device=depth_01.device, dtype=depth_01.dtype)
    depth_kernel_tensor = torch.ones(depth_kernel, depth_kernel, device=depth_01.device, dtype=depth_01.dtype)

    edges_small = morphology.dilation(depth_edges.unsqueeze(1), edge_kernel_tensor).squeeze(1)
    dilated_depth = morphology.dilation(depth_01.unsqueeze(1), depth_kernel_tensor).squeeze(1)
    diff = dilated_depth - depth_01

    background_large = ((diff > bg_diff_th) & (edges_small > 0.5)).float()
    foreground_small = (edges_small > 0.5).float() * (1.0 - background_large)
    return foreground_small, background_large, depth_edges

def set_last_column_weight(weight, value=1.0):
    """
    The last column is assigned a constant weight instead of using RGB gradients.
    """
    if weight.ndim == 4:
        weight = weight.squeeze(1)
    if weight.ndim != 3:
        raise ValueError(f"Expected weight shape (B,H,W) or (B,1,H,W), got {tuple(weight.shape)}")
    weight = weight.clone()
    weight[..., -1] = value
    return weight


def clamp_last_column_to_quantile(depth, q=0.10, detach_quantile=True):
    """
    Student-only stabilization:
    clamp the last column to each image's q-quantile after std normalization.
    Supported shapes:
      (B, H, W), (B, 1, H, W), (B, T, 1, H, W)
    """
    if depth.ndim == 5:
        b, t, c, h, w = depth.shape
        flat_depth = depth.reshape(b * t, c, h, w)
        flat_depth = clamp_last_column_to_quantile(flat_depth, q=q, detach_quantile=detach_quantile)
        return flat_depth.view(b, t, c, h, w)

    if depth.ndim == 4:
        b, c, h, w = depth.shape
        if c != 1:
            raise ValueError(f"Expected channel dim == 1, got {c}")
        src = depth.detach() if detach_quantile else depth
        qv = torch.quantile(src.view(b, -1), q, dim=1, keepdim=True).view(b, 1, 1).to(depth.dtype)
        depth = depth.clone()
        depth[..., -1] = qv.expand(b, 1, h)
        return depth

    if depth.ndim == 3:
        return clamp_last_column_to_quantile(depth.unsqueeze(1), q=q, detach_quantile=detach_quantile).squeeze(1)

    raise ValueError(f"Unsupported depth shape: {tuple(depth.shape)}")


@torch.no_grad()
def build_random_gt_flag(
    batch_size,
    clip_length,
    device,
    first_frame_prob=0.2,
    extra_supervision_mask=None,
    dense_supervision=False,
):
    """
    Build GT_flag:
      - mp4 clip: randomly sample one supervised frame per clip;
      - frame 0 has probability 0.2;
      - other frames share the remaining probability;
      - extra replaced static-image frames can be appended as additional 1s;
      - if dense_supervision=True, all frames are supervised.
    """
    if clip_length < 1:
        raise ValueError("clip_length must be >= 1")

    if dense_supervision:
        gt_flag = torch.ones(batch_size, clip_length, device=device, dtype=torch.float32)
    else:
        if clip_length == 1:
            probs = torch.ones(1, device=device, dtype=torch.float32)
        else:
            remain_prob = max(0.0, 1.0 - first_frame_prob)
            other_prob = remain_prob / (clip_length - 1)
            probs = torch.full((clip_length,), other_prob, device=device, dtype=torch.float32)
            probs[0] = first_frame_prob

        sampled_idx = torch.multinomial(probs.expand(batch_size, -1), num_samples=1, replacement=True)
        gt_flag = torch.zeros(batch_size, clip_length, device=device, dtype=torch.float32)
        gt_flag.scatter_(1, sampled_idx, 1.0)

    if extra_supervision_mask is not None:
        extra_supervision_mask = extra_supervision_mask.to(device=device, dtype=torch.float32)
        gt_flag = torch.maximum(gt_flag, extra_supervision_mask)

    return gt_flag


@torch.no_grad()
def build_pair_cut_mask_from_rgb(
    rgb_clip,
    ssim_threshold=0.45,
):
    """
    Use SSIM only for shot-cut detection / temporal reset.
    This is intentionally decoupled from GT_flag construction.
    """
    assert rgb_clip.ndim == 5 and rgb_clip.shape[2] == 3
    B, T, _, _, _ = rgb_clip.shape

    if T == 1:
        empty = torch.empty(B, 0, device=rgb_clip.device, dtype=torch.float32)
        return empty, torch.empty(B, 0, device=rgb_clip.device, dtype=torch.bool), torch.empty(0, device=rgb_clip.device, dtype=torch.float32)

    x = rgb_clip.float()
    if x.max() > 1.5:
        x = x / 255.0
    x = x.clamp(0.0, 1.0)

    x_small = F.interpolate(
        x.view(B * T, 3, x.shape[-2], x.shape[-1]),
        size=(112, 112),
        mode="area",
    ).view(B, T, 3, 112, 112)

    prev = x_small[:, :-1].reshape(B * (T - 1), 3, 112, 112)
    cur = x_small[:, 1:].reshape(B * (T - 1), 3, 112, 112)
    pair_ssim = ssim(prev, cur).reshape(B, T - 1).clamp(0.0, 1.0)
    pair_cut_mask = pair_ssim < ssim_threshold
    pair_keep_weight = (~pair_cut_mask).float().reshape(B * (T - 1))
    return pair_ssim, pair_cut_mask, pair_keep_weight


@torch.no_grad()
def color_gradient_weight_mse(
    rgb_bt,
    alpha=50.0,
    eps=1e-3,
):
    """
    Base MSE weight from RGB gradients.
    Stronger color edge / texture -> larger weight.
    """
    assert rgb_bt.ndim == 4 and rgb_bt.shape[1] == 3
    x = rgb_bt.float()
    if x.max() > 1.5:
        x = x / 255.0
    x = x.clamp(0.0, 1.0)

    grad = kornia.filters.spatial_gradient(x, mode="sobel", order=1)
    gx = grad[:, :, 0]
    gy = grad[:, :, 1]
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12).mean(dim=1)

    weight = 1.0 - torch.exp(-alpha * torch.clamp_min(mag, 0.0))
    weight = weight + eps
    weight = weight / weight.mean().clamp_min(1e-6)
    return weight


@torch.no_grad()
def build_mse_weight_map(
    rgb_bt,
    background_region_large,
    bg_suppress_ratio=0.95,
    grad_alpha=50.0,
    last_col_weight=1.0,
):
    """
    Build depth MSE weights:
      1) mse_weight_map0 = color_gradient_weight_mse(rgb)
      2) multiply by (1 - background_region_large * 0.95)
      3) apply fixed last-column correction
    """
    mse_weight_map0 = color_gradient_weight_mse(rgb_bt, alpha=grad_alpha)
    mse_weight_map = mse_weight_map0 * (1.0 - background_region_large * bg_suppress_ratio)
    mse_weight_map = set_last_column_weight(mse_weight_map, value=last_col_weight)
    return mse_weight_map