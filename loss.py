import torch
import torch.nn as nn   
from gmflow.geometry import *
from utils import *

def gt_gradient_mse(prediction, target, mask=None, weight=None):
    """
    Gradient consistency on (already std-normalized) depth.
    Input shape: (B, H, W) or (B, 1, H, W)
    """
    if prediction.ndim == 4:
        prediction = prediction.squeeze(1)
    if target.ndim == 4:
        target = target.squeeze(1)

    if mask is None:
        mask = torch.ones_like(prediction)
    elif mask.ndim == 4:
        mask = mask.squeeze(1)

    diff = prediction - target
    if weight is not None:
        if weight.ndim == 4:
            weight = weight.squeeze(1)
        diff = diff * weight
    diff = diff * mask

    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = mask[:, :, 1:] * mask[:, :, :-1]
    grad_x = grad_x * mask_x

    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = mask[:, 1:, :] * mask[:, :-1, :]
    grad_y = grad_y * mask_y

    loss_x = grad_x.sum() / (mask_x.sum() + 1e-8)
    loss_y = grad_y.sum() / (mask_y.sum() + 1e-8)
    return 0.5 * (loss_x + loss_y)

def batch_plane_consistency_loss(depth, mask):
    """
    depth: (B, H, W)
    mask: (B, H, W)
    """
    mask = mask.float()
    valid_samples = mask.sum(dim=[1, 2]) > 0
    if not torch.any(valid_samples):
        return depth.sum() * 0.0

    depth = depth[valid_samples]
    mask = mask[valid_samples]

    valid_cnts = torch.sum(mask, dim=[1, 2], keepdim=True).clamp(min=1.0)

    plane_depth = torch.sum(depth * mask, dim=[1, 2], keepdim=True) / valid_cnts

    squared_diff = (depth - plane_depth) ** 2
    loss_per_pixel = squared_diff * mask

    loss_per_sample = torch.sum(loss_per_pixel, dim=[1, 2]) / valid_cnts.squeeze()

    return torch.mean(loss_per_sample)

def temporloss(pred_curr_std, pred_prev_orig, fwd_flow, bwd_flow, pair_weight=None, time_weight_map=None):
    # Warp
    warped_prev_raw = flow_warp(pred_prev_orig, bwd_flow)

    # Keep temporal diff in standardized relative depth space.
    warped_prev_std = std_normalize(warped_prev_raw.squeeze(1)).unsqueeze(1)

    diff_depth_curr = torch.abs(pred_curr_std - warped_prev_std)

    _, bwd_occ = forward_backward_consistency_check(fwd_flow, bwd_flow)
    bwd_bound = compute_out_of_boundary_mask(bwd_flow)
    valid_mask_bwd = (1.0 - bwd_occ.unsqueeze(1).float()) * (bwd_bound.unsqueeze(1).float())
    valid_mask_bwd[..., -1] = 0.0 

    if time_weight_map is not None:
        if time_weight_map.ndim == 3:
            time_weight_map = time_weight_map.unsqueeze(1)
        time_weight_map = time_weight_map.to(device=diff_depth_curr.device, dtype=diff_depth_curr.dtype)
        valid_mask_bwd = valid_mask_bwd * time_weight_map
    
    loss_bwd = torch.sum(diff_depth_curr * valid_mask_bwd, dim=[1,2,3]) / (torch.sum(valid_mask_bwd, dim=[1,2,3])+1e-8)
    pair_loss = loss_bwd
    
    if pair_weight is None:
        return torch.mean(pair_loss)
    if pair_weight.ndim > 1:
        pair_weight = pair_weight.reshape(-1)
    pair_weight = pair_weight.to(device=pair_loss.device, dtype=pair_loss.dtype).clamp(0.0, 1.0)
    return torch.sum(pair_loss * pair_weight) / (torch.sum(pair_weight) + 1e-8)

def depth_mse_loss(pred, target, mask=None, weight=None):
    """
    Mean Squared Error loss for depth
    depth_mse_loss = (depth_teacher - depth_pred)^2 * w_depth

    Args:
        pred: (B, C, H, W) predicted depth
        target: (B, C, H, W) target depth
        weight: (B, C, H, W) optional weight map

    Returns:
        loss: scalar
    """
    diff = (pred - target) ** 2
    if weight is not None:
        diff = diff * weight
    if mask is not None:
        denom = torch.sum(weight * mask) if weight is not None else mask.sum()
        return torch.sum(diff * mask) / (denom + 1e-8)
    else:
        return torch.mean(diff)

def depth_l1_loss(pred, target, mask=None, weight=None):
    """
    L1 loss for depth

    Args:
        pred: (B, C, H, W) predicted depth
        target: (B, C, H, W) target depth
        weight: (B, C, H, W) optional weight map

    Returns:
        loss: scalar
    """
    diff = (pred - target).abs()
    if weight is not None:
        diff = diff * weight
    if mask is not None:
        return torch.sum(diff * mask) / (mask.sum() + 1e-8)
    else:
        return torch.mean(diff)

def laplace_loss(laplace_weight_map, depth_sober_gradient):
    """
    Laplace edge smoothness loss
    laplace_loss = laplace_gradient2 * lapalace_weight_map * smooth_w

    Args:
        laplace_weight_map: (B, 1, H, W) weight map from RGB edges
        depth_sober_gradient: (B, 1, H, W) depth gradient
        smooth_w: smoothness weight

    Returns:
        loss: scalar
    """
    weighted_loss_map = laplace_weight_map * depth_sober_gradient
    valid_mask = (depth_sober_gradient > 1e-12).float()
    valid_count = valid_mask.sum()
    if valid_count < 1.0:
        return torch.tensor(0.0, device=depth_sober_gradient.device)
    return (weighted_loss_map.sum() / valid_count)
