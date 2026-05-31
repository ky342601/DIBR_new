import torch
import kornia
import kornia.filters.canny as canny
from kornia import morphology
import torch.nn.functional as F

def get_lapalace_weight_map(img, depth_teacher, kernel_size=3):
    """
        Args:
            img: input image tensor (B, C, H, W)
            depth_teacher: input (inverse) depth tensor from teacher model (B, 1, H, W)
            kernel_size: kernel size for morphology dilation
        Returns:
            lapalace_weight_map: laplace weight map tensor (B, 1, H, W)
    """
    assert img.ndim == 4 and img.shape[1] == 3
    assert 0 <= torch.min(img) <= torch.max(img) <= 1
    B, C, H, W = img.shape
    _, edges_thin = canny(img) # (B, 1, H, W)
    edges = morphology.dilation(edges_thin, torch.ones(kernel_size, kernel_size).to(img.device))

    assert depth_teacher.ndim == 4 and depth_teacher.shape[1] == 1
    flat = depth_teacher.view(B, -1)
    min_v = torch.quantile(flat, 0.01, dim=1).view(B, 1, 1, 1)# flat.min(dim=1)[0].view(B, 1, 1, 1)
    max_v = torch.quantile(flat, 0.99, dim=1).view(B, 1, 1, 1)# flat.max(dim=1)[0].view(B, 1, 1, 1)
    depth_norm = ((depth_teacher - min_v) / (max_v - min_v + 1e-12)).clamp(0.0, 1.0)
    _, depth_edges_thin = canny(depth_norm)
    depth_edges = morphology.dilation(depth_edges_thin, torch.ones(kernel_size, kernel_size).to(img.device))

    rgb_edge_mask3 = torch.clamp(edges + depth_edges, 0, 1)
    lapalace_weight_map = (rgb_edge_mask3 + 0.001)
    lapalace_weight_map[..., -1] = 1
    scale_old = lapalace_weight_map.mean()

    lapalace_weight_map = color_gradient_weight_laplacian(img)
    scale_new = lapalace_weight_map.mean()
    lapalace_weight_map = lapalace_weight_map * scale_old / scale_new

    return lapalace_weight_map

def color_gradient_weight_laplacian(img):
    """
        Args:
            img: input image tensor (B, C, H, W)
        Returns:
            color_gradient_weight: color gradient weight map tensor (B, 1, H, W)
    """
    assert img.ndim == 4 and img.shape[1] == 3
    gradient_mag = gradient_op(img)

    gradient_mag = gradient_mag.mean(dim=1, keepdim=False)
    diff_rgb = torch.clamp_min(gradient_mag, 0)

    # the smaller, the smoother
    mask_rgb = 1 - torch.exp(-(50. * diff_rgb))
    mask_rgb = mask_rgb + 0.001
    scale = mask_rgb.mean()
    mask_rgb = mask_rgb / scale
    
    return mask_rgb.unsqueeze(1)

def depth_sober_gradient(depth):
    assert depth.ndim == 4, f"depth.ndim must be 4, but got {depth.ndim}"

    gradient = kornia.filters.spatial_gradient(depth).squeeze(1)

    gradient_x = gradient[:, 0]
    gradient_left_mask = (gradient_x < -0.04).float() # origin: -0.04
    gradient_left_mask[..., -10:] = gradient_left_mask[..., -10:] * 0.1
    gradient_mask = torch.clamp(gradient_left_mask, 0, 1)
    gradient_mag_gradient_x2 = torch.abs(gradient_mask * gradient_x) ** 2

    return gradient_mag_gradient_x2.unsqueeze(1)

def depth_sober_gradient_R(depth):
    assert depth.ndim == 4, f"depth.ndim must be 4, but got {depth.ndim}"

    gradient = kornia.filters.spatial_gradient(depth).squeeze(1)

    gradient_x = gradient[:, 0]
    gradient_left_mask = (gradient_x > 0.04).float() # origin: -0.04
    gradient_left_mask[..., :10] = gradient_left_mask[..., :10] * 0.1
    gradient_mask = torch.clamp(gradient_left_mask, 0, 1)
    gradient_mag_gradient_x2 = torch.abs(gradient_mask * gradient_x) ** 2

    return gradient_mag_gradient_x2.unsqueeze(1)

def gradient_op(input_tensor):

    assert input_tensor.ndim == 4, f"shape is not (B, C, H, W)"
    grad = kornia.filters.spatial_gradient(input_tensor, mode='sobel', order=1) 
    gx = grad[:, :, 0, :, :]   # (B, C, H, W)
    gy = grad[:, :, 1, :, :]   # (B, C, H, W)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)  
    return mag
