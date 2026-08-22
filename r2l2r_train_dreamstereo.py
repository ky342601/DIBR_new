# r2l2r_one_clip_train.py
# 训练用 one-clip 版本：把输入视频 clip 当作右目 R，执行 R -> L -> R。
# 一次只处理一个 clip（默认 9 帧），不做多 clip / sliding 融合，不保存视频。
# 返回 R_gt、L_dibr、R_roundtrip、target_mask_R、context_mask_R 等训练所需数据。

import os
import sys
import cv2
import argparse
import time
import importlib
import importlib.util
import kornia
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torchvision.transforms import Compose


from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRasterizer,
    MeshRenderer,
    TexturesUV,
)

from utils import *

STUDENT_LAST_COL_Q = 0.10
ENABLE_RENDER_TIMING = False
VERBOSE_RENDER = False


def sync_cuda_if_needed():
    if ENABLE_RENDER_TIMING and torch.cuda.is_available():
        torch.cuda.synchronize()


def now_ms():
    return time.perf_counter() * 1000.0

class TextureOnlyShader(nn.Module):
    """
    只输出 UV 纹理颜色，不做 Phong 光照。
    用于 DIBR：保持右目颜色和左目原图一致，避免右目变暗。
    """

    def __init__(self, device="cpu", cameras=None):
        super().__init__()
        self.device = device
        self.cameras = cameras

    def forward(self, fragments, meshes, **kwargs):
        # texels: [N, H, W, faces_per_pixel, 3]
        texels = meshes.sample_textures(fragments)

        # faces_per_pixel=1 时，直接取第一个面片颜色
        colors = texels[..., 0, :]  # [N, H, W, 3]

        # 没有 rasterize 到 mesh 的像素
        mask = fragments.pix_to_face[..., 0] < 0  # [N, H, W]

        # 背景填黑
        colors = colors.clone()
        colors[mask] = 0.0

        alpha = (~mask).float().unsqueeze(-1)
        images = torch.cat([colors, alpha], dim=-1)  # [N, H, W, 4]

        return images


# ============================================================
# 0. 项目路径
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(CURRENT_DIR, "depth_model"))

from depth_model.depth_anything_v2.dpt_time import DepthAnythingV2_Time
from depth_model.depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet
from depth_model.dataset import OpenVidVideoDataset
from torch.utils.data import DataLoader
from tqdm import tqdm



# ============================================================
# 1. 基础参数
# ============================================================

INPUT_SIZE = 518
D_INPUT_SIZE = 350
DEFAULT_CLIP_LENGTH = 9

# ============================================================
# 全局训练配置：原来通过命令行传入的 DataLoader / 训练参数
# ============================================================

DATA_ROOT = "./data_unet/video_data"

# 当前 UNet 训练只使用 batch_data["rgb"]，不需要字幕 metadata。
# 如果你确实想沿用 OpenVidVideoDataset 的字幕增强，把下面两行改成：
# SUBTITLE_METADATA_PATH = "./data/metadata/video_data_subtitles.json"
# SUBTITLE_PROB = 0.4
SUBTITLE_METADATA_PATH = "./data_unet/metadata/video_data_subtitles.json"
SUBTITLE_PROB = 0.0
CLEAN_ONLY = True
CLIP_LENGTH = 9
BATCH_SIZE = 1
NUM_WORKERS = 2
PREFETCH_FACTOR = 2
TOTAL_STEPS = 10000
WANVACE_SAVE_DIR = "./storage/zjh/checkpoints/wanvace_r2l2r"

# 结构相似性损失权重
# loss = 1.0 * loss_char + SSIM_WEIGHT * loss_ssim + GRAD_WEIGHT * loss_grad + context_reg
SSIM_WEIGHT = 0.1
GRAD_WEIGHT = 0.05
RESIDUAL_CONTEXT_WEIGHT = 0.01
SSIM_WINDOW_SIZE = 11

# Temporal stack / optical-flow temporal consistency
TEMPORAL_STACK_RADIUS = 1
FLOW_TEMP_WEIGHT = 0.05
GMFLOW_CHECKPOINT = "./gmflow/checkpoints/gmflow_sintel-0c07dcb3.pth"



# ============================================================
# 2. 构建和训练阶段一致的预处理 transform
# ============================================================

def build_infer_transform(input_size: int = 518):
    """
    和 OpenVidVideoDataset 里的 self.transform 保持一致。

    训练阶段:
        img_np_pre = self.transform({'image': img_np.astype(np.float32) / 255.0})['image']

    推理阶段也必须:
        RGB uint8
        -> float32 / 255.0
        -> Resize
        -> NormalizeImage
        -> PrepareForNet
    """
    return Compose([
        Resize(
            width=input_size,
            height=input_size,
            resize_target=True,
            keep_aspect_ratio=False,
            ensure_multiple_of=14,
            resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        PrepareForNet(),
    ])


def preprocess_one_frame(
    frame_rgb_uint8: np.ndarray,
    transform,
) -> torch.Tensor:
    """
    单帧预处理。

    输入:
        frame_rgb_uint8:
            [H_raw, W_raw, 3], RGB, uint8, 任意分辨率

    输出:
        frame_pre:
            [3, 518, 518], float32
    """
    image = frame_rgb_uint8.astype(np.float32) / 255.0
    image_pre = transform({"image": image})["image"]
    frame_pre = torch.from_numpy(image_pre).float()

    return frame_pre


# ============================================================
# 3. 顺序读取输入视频
# ============================================================

def read_video_clip(
    video_path: str,
    input_size: int = 518,
    clip_start: int = 0,
    clip_length: int = 7,
) -> Tuple[List[np.ndarray], torch.Tensor, float]:
    """
    只读取一个连续 clip，用于训练时按 clip 构造样本。

    输入:
        video_path: 输入视频路径。
        clip_start: 起始帧编号。
        clip_length: clip 帧数，默认 7。

    返回:
        raw_frames_rgb: List[[H_raw,W_raw,3] uint8 RGB]
        preprocessed_frames: [T,3,input_size,input_size]
        fps: 原视频 FPS
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if clip_length <= 0:
        raise ValueError(f"clip_length must be positive, got {clip_length}")
    if clip_start < 0:
        raise ValueError(f"clip_start must be >= 0, got {clip_start}")

    transform = build_infer_transform(input_size)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames > 0 and clip_start >= total_frames:
        cap.release()
        raise ValueError(
            f"clip_start={clip_start} is outside video length {total_frames}"
        )

    cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start)

    raw_frames_rgb: List[np.ndarray] = []
    preprocessed_frames: List[torch.Tensor] = []

    for local_idx in range(clip_length):
        ok, frame_bgr = cap.read()
        if not ok:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_pre = preprocess_one_frame(frame_rgb, transform)

        raw_frames_rgb.append(frame_rgb)
        preprocessed_frames.append(frame_pre)

    cap.release()

    if len(preprocessed_frames) == 0:
        raise RuntimeError(
            f"No frames read from video={video_path}, clip_start={clip_start}"
        )

    # 不足 clip_length 时，重复最后一帧补齐，保证模型输入 T 固定。
    if len(preprocessed_frames) < clip_length:
        last_raw = raw_frames_rgb[-1]
        last_pre = preprocessed_frames[-1]
        while len(preprocessed_frames) < clip_length:
            raw_frames_rgb.append(last_raw.copy())
            preprocessed_frames.append(last_pre.clone())

    preprocessed_frames = torch.stack(preprocessed_frames, dim=0)

    pass
    pass
    pass
    pass
    pass
    pass
    pass

    return raw_frames_rgb, preprocessed_frames, fps

# ============================================================
# 4. 加载训练好的 student 模型
# ============================================================

def load_student_model(
    checkpoint_path: str,
    device: torch.device,
    encoder: str = "vits",
    fp16: bool = False,
    fp16_decoder_checkpoint: str = "",
) -> torch.nn.Module:
    """
    加载训练好的 student 模型。

    训练阶段:
        student_model = DepthAnythingV2_Time(encoder='vits')
        torch.save(student_model.module.state_dict(), save_path)

    推理阶段:
        model = DepthAnythingV2_Time(encoder='vits')
        model.load_state_dict(...)
        model.eval()
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = DepthAnythingV2_Time(encoder=encoder)

    ckpt = torch.load(checkpoint_path, map_location="cpu")

    # 兼容不同保存格式
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]

    # 兼容 DDP 保存的 module.xxx
    clean_ckpt = {}
    for k, v in ckpt.items():
        clean_ckpt[k.replace("module.", "")] = v

    missing, unexpected = model.load_state_dict(clean_ckpt, strict=False)

    pass
    pass
    pass
    pass
    pass
    
    if fp16:
        if not fp16_decoder_checkpoint:
            raise ValueError(
                "--fp16 is set, but --fp16_decoder_checkpoint is empty. "
                "Please provide decoder_fp16_xxx.pth"
            )
        if not os.path.exists(fp16_decoder_checkpoint):
            raise FileNotFoundError(
                f"FP16 decoder checkpoint not found: {fp16_decoder_checkpoint}"
            )

        decoder_ckpt = torch.load(fp16_decoder_checkpoint, map_location="cpu")

        if isinstance(decoder_ckpt, dict) and "state_dict" in decoder_ckpt:
            decoder_ckpt = decoder_ckpt["state_dict"]
        elif isinstance(decoder_ckpt, dict) and "model" in decoder_ckpt:
            decoder_ckpt = decoder_ckpt["model"]

        clean_decoder_ckpt = {}
        for k, v in decoder_ckpt.items():
            k = k.replace("module.", "")
            if k.startswith("depth_head.") or k.startswith("time_merge."):
                clean_decoder_ckpt[k] = v

        state = model.state_dict()
        loaded_keys = []
        skipped_keys = []

        for k, v in clean_decoder_ckpt.items():
            if k in state and state[k].shape == v.shape:
                state[k] = v
                loaded_keys.append(k)
            else:
                skipped_keys.append(k)

        model.load_state_dict(state, strict=False)

        pass
        pass
        pass
        pass


    model = model.to(device)
    model.eval()

    return model


# ============================================================
# 5. 单 clip 深度推理
# ============================================================

@torch.inference_mode()
def infer_one_clip_depth(
    model: torch.nn.Module,
    preprocessed_frames: torch.Tensor,
    d_input_size: int = 350,
    fp16: bool = False,
    device: torch.device | None = None,
    label: str = "",
) -> torch.Tensor:
    """
    一次只推理一个 clip，不做多 clip、sliding、overlap 平均。

    输入:
        preprocessed_frames: [T,3,H,W]

    输出:
        depths: [T,H,W]，已按原推理逻辑逐帧 std_normalize，并修正最后一列。
    """
    assert preprocessed_frames.ndim == 4
    assert preprocessed_frames.shape[1] == 3

    prefix = f"[{label}] " if label else ""
    clip = preprocessed_frames.unsqueeze(0)  # [1,T,3,H,W]
    if device is not None:
        clip = clip.to(device, non_blocking=True)

    pass

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(fp16 and clip.is_cuda),
    ):
        try:
            pred = model(
                clip,
                d_input_size,
                d_input_size,
                pair_cut_mask=None,
            )
        except TypeError:
            pred = model(
                clip,
                d_input_size,
                d_input_size,
            )

    if isinstance(pred, (tuple, list)):
        pred = pred[0]

    assert pred.ndim == 5, f"Expected pred [1,T,1,H,W], got {pred.shape}"
    pred = pred[0, :, 0]  # [T,H,W]

    pred = std_normalize(pred)
    pred = pred.float()
    pred = clamp_last_column_to_quantile(pred, q=STUDENT_LAST_COL_Q)

    depths = pred.detach().cpu().float()
    pass
    return depths


# ============================================================
# 7. 深度图转正深度
# ============================================================

def convert_to_positive_depth(
    depth_pred: np.ndarray,
    near: float = 1.5,
    far: float = 20.0,
    eps: float = 1e-6,
    percentile_screen: float | None = 25.0,
    screen_depth: float | None = None,
) -> np.ndarray:
    """
    将模型输出的逆深度转为正深度。

    根据图中逻辑：
        1. 模型输出的 depth_pred 是逆深度，且数值范围不确定；
        2. 统计逆深度的 min/max，将其归一化得到 d_inv；
        3. 假定最近深度 near=1.5，最远深度 far=20；
        4. 使用公式：
               d = near / max(d_inv, near / far)

           其中 near / far = 1.5 / 20 = 0.075，
           用来防止 d_inv 太小导致深度无限大。

    输入:
        depth_pred:
            [H, W]，模型预测的逆深度 / 相对逆深度。
            通常数值越大表示越近，数值越小表示越远。

        near:
            最近深度，图中为 1.5。

        far:
            最远深度，图中为 20。

        percentile_screen:
            可选。图中提到“将深度的 25% 分位对其到屏幕深度后”。
            如果你希望把某个分位点对齐到 screen_depth，可以启用。
            默认 25.0。

        screen_depth:
            屏幕深度 / 零视差面深度。
            如果为 None，则不做屏幕深度对齐。

    输出:
        depth:
            [H, W]，正深度，数值越小越近，数值越大越远。
    """

    d = depth_pred.astype(np.float32)
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

    # 1. 统计逆深度的 min/max
    inv_min = float(d.min())
    inv_max = float(d.max())

    # 避免整张图数值完全一样
    denom = max(inv_max - inv_min, eps)

    # 2. 归一化得到 d_inv，范围约 [0, 1]
    d_inv = (d - inv_min) / denom

    # 3. 防止 d_inv 太小导致 depth 爆炸
    # 图中公式：d = 1.5 / max(d_inv, 1.5 / 20)
    inv_floor = near / far
    d_inv_safe = np.maximum(d_inv, inv_floor)

    # 4. 逆深度转正深度
    depth = near / d_inv_safe

    # 理论上 depth 范围约为 [near, far]
    depth = np.clip(depth, near, far)

    # 5. 可选：把 25% 分位深度对齐到屏幕深度 / 零视差面
    # 图中提到“将深度的25%分位对其到屏幕深度后”
    if screen_depth is not None and percentile_screen is not None:
        ref_depth = float(np.percentile(depth, percentile_screen))
        if ref_depth > eps:
            scale = screen_depth / ref_depth
            depth = depth * scale
            depth = np.clip(depth, near, far)

    return depth.astype(np.float32)

# ============================================================
# 8. 相机内参处理
# ============================================================

def make_default_intrinsics(width: int, height: int):
    """
    如果没有真实相机内参，给一个近似 pinhole 相机内参。

    注意:
        这不是物理真实内参，只是用于 DIBR 视觉效果。
    """
    fx = max(width, height)
    fy = max(width, height)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    return fx, fy, cx, cy


def scale_intrinsics_to_depth_grid(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    src_width: int,
    src_height: int,
    depth_width: int = 518,
    depth_height: int = 518,
):
    """
    将原图分辨率下的内参缩放到深度图网格分辨率。

    原图:      W_raw x H_raw
    深度网格:  Wd x Hd，一般 518 x 518
    """
    sx = depth_width / float(src_width)
    sy = depth_height / float(src_height)

    fx_d = fx * sx
    fy_d = fy * sy
    cx_d = cx * sx
    cy_d = cy * sy

    return fx_d, fy_d, cx_d, cy_d


# ============================================================
# 9. 深度图反投影为 3D mesh
# ============================================================

@torch.inference_mode()
def compute_gradient_left_mask_np(
    depth_pred: np.ndarray,
    threshold: float = -0.04,
    attenuate_right_cols: int = 10,
) -> np.ndarray:
    """
    根据训练里用的 depth_sober_gradient 逻辑，提取 gradient_left_mask。

    输入:
        depth_pred:
            [H, W]，模型输出的逆深度/相对深度，越大通常越近。

    输出:
        mask:
            [H, W]，float32，0/1 mask。
            1 表示 gradient_x < threshold 的左边缘区域。
    """
    depth_t = torch.from_numpy(depth_pred).float()[None, None]  # [1,1,H,W]

    gradient = kornia.filters.spatial_gradient(depth_t).squeeze(1)  # [1,2,H,W]
    gradient_x = gradient[:, 0]  # [1,H,W]

    gradient_left_mask = (gradient_x < threshold).float()

    if attenuate_right_cols > 0:
        gradient_left_mask[..., -attenuate_right_cols:] = (
            gradient_left_mask[..., -attenuate_right_cols:] * 0.1
        )

    # 用于 M2SVid mask 时建议二值化；右侧被降到 0.1 的区域不作为强 mask。
    mask = (gradient_left_mask[0] > 0.5).float().cpu().numpy()

    return mask.astype(np.float32)


def build_grid_faces(height: int, width: int, device: torch.device) -> torch.Tensor:
    """
    为 H x W 网格构建三角面片。

    每个相邻 2x2 像素块拆成两个三角形。
    输出:
        faces: [2 * (H - 1) * (W - 1), 3]

    这里使用和 build_grid_faces_with_depth_cut() 一致的向量化 meshgrid 写法，
    避免 Python 双重 for 循环在 518x518 网格上构建约 53 万个三角形时成为瓶颈。
    """
    if height < 2 or width < 2:
        raise ValueError(f"height and width must be >= 2, got {height}x{width}")

    yy, xx = np.meshgrid(
        np.arange(height - 1, dtype=np.int64),
        np.arange(width - 1, dtype=np.int64),
        indexing="ij",
    )

    v00 = yy * width + xx
    v01 = yy * width + (xx + 1)
    v10 = (yy + 1) * width + xx
    v11 = (yy + 1) * width + (xx + 1)

    # 两个三角形，顺序保持和旧版 build_grid_faces() 一致：
    # tri1: v00, v10, v01
    # tri2: v01, v10, v11
    tri1 = np.stack([v00, v10, v01], axis=-1).reshape(-1, 3)
    tri2 = np.stack([v01, v10, v11], axis=-1).reshape(-1, 3)
    faces = np.concatenate([tri1, tri2], axis=0)

    return torch.from_numpy(faces).long().to(device)

def build_grid_faces_with_depth_cut(
    z: np.ndarray,
    device: torch.device,
    depth_edge_ratio: float = 0.12,
    depth_edge_abs: float | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    根据深度不连续切断 mesh faces。

    z:
        [H, W] 正深度，越小越近，越大越远。

    depth_edge_ratio:
        相对深度差阈值。
        对一个三角形，如果:
            (max_z - min_z) / min_z > depth_edge_ratio
        就认为它跨越了前景/背景边界，删除该 face。

    depth_edge_abs:
        可选绝对深度差阈值。
        如果不为 None，则:
            max_z - min_z > depth_edge_abs
        也会删除该 face。

    返回:
        faces: [F, 3]
    """
    z = np.asarray(z, dtype=np.float32)
    h, w = z.shape

    yy, xx = np.meshgrid(
        np.arange(h - 1, dtype=np.int64),
        np.arange(w - 1, dtype=np.int64),
        indexing="ij",
    )

    v00 = yy * w + xx
    v01 = yy * w + (xx + 1)
    v10 = (yy + 1) * w + xx
    v11 = (yy + 1) * w + (xx + 1)

    # 两个三角形:
    # tri1: v00, v10, v01
    # tri2: v01, v10, v11
    tri1 = np.stack([v00, v10, v01], axis=-1).reshape(-1, 3)
    tri2 = np.stack([v01, v10, v11], axis=-1).reshape(-1, 3)
    faces = np.concatenate([tri1, tri2], axis=0)

    z_flat = z.reshape(-1)
    tri_z = z_flat[faces]  # [F, 3]

    z_min = tri_z.min(axis=1)
    z_max = tri_z.max(axis=1)
    z_diff = z_max - z_min

    rel_diff = z_diff / np.maximum(z_min, eps)

    keep = rel_diff <= depth_edge_ratio

    if depth_edge_abs is not None:
        keep = keep & (z_diff <= depth_edge_abs)

    # 过滤 NaN / Inf
    keep = keep & np.isfinite(tri_z).all(axis=1)

    faces = faces[keep]

    if faces.shape[0] == 0:
        # 极端兜底，避免整张图没有 face
        return build_grid_faces(h, w, device)

    return torch.from_numpy(faces).long().to(device)


def depth_to_mesh_vertices(
    z: np.ndarray,
    fx_d: float,
    fy_d: float,
    cx_d: float,
    cy_d: float,
    device: torch.device,
) -> torch.Tensor:
    """
    将正深度 Z 反投影到左目相机坐标系。

    输入:
        z:
            [Hd, Wd] 正深度

    输出:
        verts:
            [Hd*Wd, 3]
    """
    height, width = z.shape

    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )

    z_np = z.astype(np.float32)

    x_np = -(xx - cx_d) / fx_d * z_np
    y_np = -(yy - cy_d) / fy_d * z_np

    # PyTorch3D 相机坐标中通常 +Z 朝向场景。
    verts_np = np.stack([x_np, y_np, z_np], axis=-1).reshape(-1, 3)

    verts = torch.from_numpy(verts_np).float().to(device)
    return verts


# ============================================================
# 10. UV 和纹理构建
# ============================================================

def build_grid_uvs(
    depth_height: int,
    depth_width: int,
    device: torch.device,
    flip_v: bool = True,
) -> torch.Tensor:
    """
    构建每个顶点对应的 UV 坐标。

    输出:
        verts_uvs: [Hd*Wd, 2]

    说明:
        PyTorch3D 的 UV v 轴方向和图像 y 轴可能相反。
        如果贴图上下颠倒，把 flip_v 改成 False。
    """
    yy, xx = np.meshgrid(
        np.arange(depth_height, dtype=np.float32),
        np.arange(depth_width, dtype=np.float32),
        indexing="ij",
    )

    u = xx / max(depth_width - 1, 1)

    if flip_v:
        v = 1.0 - yy / max(depth_height - 1, 1)
    else:
        v = yy / max(depth_height - 1, 1)

    uv_np = np.stack([u, v], axis=-1).reshape(-1, 2)
    verts_uvs = torch.from_numpy(uv_np).float().to(device)
    return verts_uvs


def make_texture_from_rgb(
    frame_rgb: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """
    原图 RGB 转 PyTorch3D texture map。

    输入:
        frame_rgb:
            [H_raw, W_raw, 3], uint8, RGB

    输出:
        maps:
            [1, H_raw, W_raw, 3], float32, 0~1
    """
    tex = frame_rgb.astype(np.float32) / 255.0
    tex = torch.from_numpy(tex).float().to(device)
    tex = tex.unsqueeze(0)
    return tex


# ============================================================
# 11. PyTorch3D 右目渲染
# ============================================================

def build_texture_renderer(
    raw_h: int,
    raw_w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    baseline: float,
    device: torch.device,
    blur_radius: float = 0.0,
    faces_per_pixel: int = 1,
):
    """
    构建并复用 PyTorch3D camera / rasterizer / renderer。
    同一个 clip 内 raw size、intrinsics、baseline 不变时，不必每帧重建 renderer。
    """
    R = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
    T = torch.tensor([[baseline, 0.0, 0.0]], dtype=torch.float32, device=device)

    cameras = PerspectiveCameras(
        focal_length=torch.tensor([[fx, fy]], dtype=torch.float32, device=device),
        principal_point=torch.tensor([[cx, cy]], dtype=torch.float32, device=device),
        R=R,
        T=T,
        image_size=torch.tensor([[raw_h, raw_w]], dtype=torch.float32, device=device),
        in_ndc=False,
        device=device,
    )

    raster_settings = RasterizationSettings(
        image_size=(raw_h, raw_w),
        blur_radius=blur_radius,
        faces_per_pixel=faces_per_pixel,
        cull_backfaces=False,
    )

    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(
            cameras=cameras,
            raster_settings=raster_settings,
        ),
        shader=TextureOnlyShader(
            device=device,
            cameras=cameras,
        ),
    )
    return renderer


@torch.inference_mode()
def render_right_view_pytorch3d(
    frame_rgb: np.ndarray,
    z_518: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    baseline: float,
    device: torch.device,
    faces_cache: Optional[torch.Tensor] = None,
    uvs_cache: Optional[torch.Tensor] = None,
    faces_uvs_cache: Optional[torch.Tensor] = None,
    renderer: Optional[MeshRenderer] = None,
    blur_radius: float = 0.0,
    faces_per_pixel: int = 1,
    enable_depth_face_cut: bool = True,
    depth_edge_ratio: float = 0.12,
    depth_edge_abs: float | None = None,
    enable_hole_inpaint: bool = True,
    inpaint_radius: int = 3,
    extra_mask_texture: Optional[np.ndarray] = None,
    return_extra_mask: bool = False,
    verbose: bool = False,
):
    """
    用 PyTorch3D 将 source RGB + 深度 mesh 渲染到由 baseline 指定的新视角。
    优化版：renderer 可从外部传入复用；默认关闭 cuda synchronize 和逐帧详细 print。
    """
    t_all0 = now_ms() if (ENABLE_RENDER_TIMING or verbose) else 0.0

    raw_h, raw_w = frame_rgb.shape[:2]
    depth_h, depth_w = z_518.shape[:2]

    fx_d, fy_d, cx_d, cy_d = scale_intrinsics_to_depth_grid(
        fx, fy, cx, cy,
        src_width=raw_w,
        src_height=raw_h,
        depth_width=depth_w,
        depth_height=depth_h,
    )

    verts = depth_to_mesh_vertices(
        z=z_518,
        fx_d=fx_d,
        fy_d=fy_d,
        cx_d=cx_d,
        cy_d=cy_d,
        device=device,
    )

    if enable_depth_face_cut:
        faces = build_grid_faces_with_depth_cut(
            z=z_518,
            device=device,
            depth_edge_ratio=depth_edge_ratio,
            depth_edge_abs=depth_edge_abs,
        )
        faces_uvs = faces.clone()
    else:
        faces = faces_cache if faces_cache is not None else build_grid_faces(depth_h, depth_w, device)
        faces_uvs = faces_uvs_cache if faces_uvs_cache is not None else faces.clone()

    verts_uvs = uvs_cache if uvs_cache is not None else build_grid_uvs(depth_h, depth_w, device, flip_v=True)

    texture_maps = make_texture_from_rgb(frame_rgb, device)
    textures = TexturesUV(
        maps=texture_maps,
        faces_uvs=[faces_uvs],
        verts_uvs=[verts_uvs],
    )
    mesh = Meshes(verts=[verts], faces=[faces], textures=textures)

    if renderer is None:
        renderer = build_texture_renderer(
            raw_h=raw_h,
            raw_w=raw_w,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            baseline=baseline,
            device=device,
            blur_radius=blur_radius,
            faces_per_pixel=faces_per_pixel,
        )

    rendered = renderer(mesh)
    extra_mask_right_np = None

    if extra_mask_texture is not None:
        mask_tex = extra_mask_texture.astype(np.float32)
        if mask_tex.ndim == 2:
            mask_tex = mask_tex[..., None]
        if mask_tex.shape[-1] == 1:
            mask_tex = np.repeat(mask_tex, 3, axis=-1)
        if mask_tex.max() > 1.5:
            mask_tex = mask_tex / 255.0
        mask_tex = np.clip(mask_tex, 0.0, 1.0)

        mask_maps = torch.from_numpy(mask_tex).float().to(device).unsqueeze(0)
        mask_textures = TexturesUV(
            maps=mask_maps,
            faces_uvs=[faces_uvs],
            verts_uvs=[verts_uvs],
        )
        mask_mesh = Meshes(verts=[verts], faces=[faces], textures=mask_textures)
        rendered_mask = renderer(mask_mesh)

        mask_val = rendered_mask[0, ..., 0]
        mask_alpha = rendered_mask[0, ..., 3]
        extra_mask_right = ((mask_val > 0.5) & (mask_alpha > 0.5)).float()
        extra_mask_right_np = extra_mask_right.detach().cpu().numpy().astype(np.uint8) * 255

    rgba = rendered[0]
    right = rgba[..., :3]
    alpha = rgba[..., 3]

    right_np = right.detach().cpu().numpy()
    right_np = np.clip(right_np * 255.0, 0, 255).astype(np.uint8)

    if verbose or VERBOSE_RENDER:
        t_all1 = now_ms()
        pass

    if return_extra_mask:
        if extra_mask_right_np is None:
            extra_mask_right_np = np.zeros(right_np.shape[:2], dtype=np.uint8)
        return right_np, extra_mask_right_np

    return right_np

# ============================================================
# 12. SBS 拼接和 ffmpeg 高质量导出
# ============================================================



def preprocess_rgb_frames_sequence(
    frames_rgb: List[np.ndarray],
    input_size: int = 518,
) -> torch.Tensor:
    """
    将内存中的 RGB 帧序列预处理成网络输入。

    输入:
        frames_rgb: List[[H,W,3] uint8 RGB]
    输出:
        preprocessed_frames: [N,3,input_size,input_size]
    """
    transform = build_infer_transform(input_size)
    preprocessed = []
    for i, frame in enumerate(frames_rgb):
        frame_pre = preprocess_one_frame(frame, transform)
        preprocessed.append(frame_pre)
        if (i + 1) % 10 == 0 or i == 0 or i == len(frames_rgb) - 1:
            pass
    return torch.stack(preprocessed, dim=0)


@torch.inference_mode()
def infer_depths_from_preprocessed(
    model: torch.nn.Module,
    preprocessed_frames: torch.Tensor,
    args,
    device: torch.device,
    label: str = "",
) -> torch.Tensor:
    """
    训练用 one-clip 推理入口：不做 sliding，不做 overlap 融合。
    """
    return infer_one_clip_depth(
        model=model,
        preprocessed_frames=preprocessed_frames,
        d_input_size=args.d_input_size,
        fp16=args.fp16,
        device=device,
        label=label,
    )


@torch.inference_mode()
def render_frames_from_depths_memory(
    raw_frames_rgb: List[np.ndarray],
    depths: torch.Tensor,
    device: torch.device,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    baseline: float = 0.06,
    near: float = 1.5,
    far: float = 20.0,
    enable_depth_face_cut: bool = True,
    depth_edge_ratio: float = 0.12,
    depth_edge_abs: float | None = None,
    enable_hole_inpaint: bool = True,
    inpaint_radius: int = 3,
    mask_depths: Optional[torch.Tensor] = None,
    gradient_left_threshold: float = -0.04,
    gradient_mask_dilate: int = 0,
    return_projected_mask: bool = False,
    label: str = "Render",
    verbose: bool = False,
):
    """
    内存版渲染函数。优化版：
      1. camera / rasterizer / renderer 在 clip 内只创建一次；
      2. 默认关闭逐帧 timing synchronize / 详细 print；
      3. faces / uvs 在不开 depth face cut 时复用。
    """
    if isinstance(depths, torch.Tensor):
        depths_np = depths.detach().cpu().float().numpy()
    else:
        depths_np = np.asarray(depths, dtype=np.float32)

    if mask_depths is not None:
        if isinstance(mask_depths, torch.Tensor):
            mask_depths_np = mask_depths.detach().cpu().float().numpy()
        else:
            mask_depths_np = np.asarray(mask_depths, dtype=np.float32)
    else:
        mask_depths_np = None

    assert depths_np.ndim == 3, f"depths should be [N,H,W], got {depths_np.shape}"
    num_frames = min(len(raw_frames_rgb), depths_np.shape[0])
    raw_frames_rgb = raw_frames_rgb[:num_frames]
    depths_np = depths_np[:num_frames]
    if mask_depths_np is not None:
        mask_depths_np = mask_depths_np[:num_frames]

    raw_h, raw_w = raw_frames_rgb[0].shape[:2]
    if fx is None or fy is None or cx is None or cy is None:
        fx0, fy0, cx0, cy0 = make_default_intrinsics(raw_w, raw_h)
        fx = fx if fx is not None else fx0
        fy = fy if fy is not None else fy0
        cx = cx if cx is not None else cx0
        cy = cy if cy is not None else cy0

    if verbose:
        pass
        pass

    depth_h, depth_w = depths_np.shape[1:]
    faces_cache = build_grid_faces(depth_h, depth_w, device)
    uvs_cache = build_grid_uvs(depth_h, depth_w, device, flip_v=True)
    faces_uvs_cache = faces_cache.clone()

    renderer = build_texture_renderer(
        raw_h=raw_h,
        raw_w=raw_w,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=baseline,
        device=device,
    )

    rendered_frames: List[np.ndarray] = []
    projected_masks: List[np.ndarray] = []

    for i in range(num_frames):
        frame_rgb = raw_frames_rgb[i]
        depth_i = depths_np[i]

        z_i = convert_to_positive_depth(
            depth_pred=depth_i,
            near=near,
            far=far,
            percentile_screen=25.0,
        )

        extra_mask_texture = None
        if mask_depths_np is not None:
            mask_518 = compute_gradient_left_mask_np(
                mask_depths_np[i],
                threshold=gradient_left_threshold,
                attenuate_right_cols=10,
            )
            # M2SVid mask 逻辑：先在 source depth-space 中可选膨胀，
            # 再作为 extra_mask_texture 跟随 mesh 投影到目标视角。
            if gradient_mask_dilate is not None and gradient_mask_dilate > 0:
                kernel = np.ones((gradient_mask_dilate, gradient_mask_dilate), np.uint8)
                mask_518 = cv2.dilate(
                    (mask_518 > 0.5).astype(np.uint8),
                    kernel,
                    iterations=1,
                ).astype(np.float32)
            extra_mask_texture = cv2.resize(
                mask_518,
                (raw_w, raw_h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.float32)

        result = render_right_view_pytorch3d(
            frame_rgb=frame_rgb,
            z_518=z_i,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            baseline=baseline,
            device=device,
            faces_cache=faces_cache,
            uvs_cache=uvs_cache,
            faces_uvs_cache=faces_uvs_cache,
            renderer=renderer,
            enable_depth_face_cut=enable_depth_face_cut,
            depth_edge_ratio=depth_edge_ratio,
            depth_edge_abs=depth_edge_abs,
            enable_hole_inpaint=enable_hole_inpaint,
            inpaint_radius=inpaint_radius,
            extra_mask_texture=extra_mask_texture,
            return_extra_mask=return_projected_mask,
            verbose=False,
        )

        if return_projected_mask:
            rendered_rgb, projected_mask = result
            projected_masks.append(projected_mask)
        else:
            rendered_rgb = result

        rendered_frames.append(rendered_rgb)

    if verbose:
        pass

    return rendered_frames, projected_masks

@torch.inference_mode()
def build_lap_masks_torch(
    depths: torch.Tensor,
    raw_h: int,
    raw_w: int,
    gradient_left_threshold: float = -0.04,
    dilate_kernel: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    批量计算 target_mask：depth 上 gradient_x < threshold 的区域。
    输出 [T,1,raw_h,raw_w] float32 0/1。相比逐帧 numpy/cv2 版本，减少 Python 循环和 numpy<->torch 来回转换。
    """
    if device is None:
        device = depths.device if isinstance(depths, torch.Tensor) else torch.device("cpu")

    if not isinstance(depths, torch.Tensor):
        depths = torch.as_tensor(depths, dtype=torch.float32)
    depths = depths.to(device=device, dtype=torch.float32)
    assert depths.ndim == 3, f"Expected depths [T,H,W], got {depths.shape}"

    depth_4d = depths.unsqueeze(1)  # [T,1,H,W]
    gradient = kornia.filters.spatial_gradient(depth_4d).squeeze(1)  # [T,2,H,W]
    gradient_x = gradient[:, 0:1]  # [T,1,H,W]
    mask = (gradient_x < gradient_left_threshold).float()
    mask[..., -10:] = mask[..., -10:] * 0.1
    mask = (mask > 0.5).float()

    mask = F.interpolate(mask, size=(raw_h, raw_w), mode="nearest")

    if dilate_kernel is not None and dilate_kernel > 1:
        if dilate_kernel % 2 == 0:
            dilate_kernel += 1
        pad = dilate_kernel // 2
        mask = F.max_pool2d(mask, kernel_size=dilate_kernel, stride=1, padding=pad)
        mask = (mask > 0.5).float()

    return mask.detach().cpu()


# 兼容旧调用名。
def build_left_lap_masks_raw(
    depths: torch.Tensor,
    raw_frames_rgb: List[np.ndarray],
    gradient_left_threshold: float = -0.04,
    dilate_kernel: int = 3,
):
    raw_h, raw_w = raw_frames_rgb[0].shape[:2]
    masks_t = build_lap_masks_torch(
        depths=depths,
        raw_h=raw_h,
        raw_w=raw_w,
        gradient_left_threshold=gradient_left_threshold,
        dilate_kernel=dilate_kernel,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    return [(m[0].numpy() > 0.5).astype(np.uint8) * 255 for m in masks_t]

def intersect_projected_and_left_masks(
    projected_masks_r_to_l: List[np.ndarray],
    masks_l_lap_dilated: List[np.ndarray],
):
    """
    宽松版 target_mask_L：
        target_mask_L = projected_mask_R_to_L * dilate(mask_L_lap, 3)
    """
    n = min(len(projected_masks_r_to_l), len(masks_l_lap_dilated))
    target_masks = []
    for i in range(n):
        a = (projected_masks_r_to_l[i] > 0)
        b = (masks_l_lap_dilated[i] > 0)
        target = (a & b).astype(np.uint8) * 255
        target_masks.append(target)
    return target_masks


# ============================================================
# 15. 主入口
# ============================================================


@torch.inference_mode()
def build_context_masks_torch(
    target_masks: torch.Tensor,
    dilate_kernel: int = 41,
) -> torch.Tensor:
    """
    target_masks: [T,1,H,W] 0/1 tensor。
    return: [T,1,H,W] 0/1 tensor。
    """
    if not isinstance(target_masks, torch.Tensor):
        target_masks = torch.as_tensor(target_masks, dtype=torch.float32)
    context = (target_masks > 0.5).float()
    if dilate_kernel is not None and dilate_kernel > 1:
        if dilate_kernel % 2 == 0:
            dilate_kernel += 1
        pad = dilate_kernel // 2
        context = F.max_pool2d(context, kernel_size=dilate_kernel, stride=1, padding=pad)
        context = (context > 0.5).float()
    return context.detach().cpu()


# 兼容旧 list[np.ndarray] 调用。
def build_context_masks_from_target(
    target_masks: List[np.ndarray],
    dilate_kernel: int = 41,
):
    if isinstance(target_masks, torch.Tensor):
        return build_context_masks_torch(target_masks, dilate_kernel=dilate_kernel)
    masks_t = _mask_frames_to_tensor(target_masks)
    context_t = build_context_masks_torch(masks_t, dilate_kernel=dilate_kernel)
    return [(m[0].numpy() > 0.5).astype(np.uint8) * 255 for m in context_t]

# ============================================================
# 15. one-clip 训练数据构造：R -> L -> R
# ============================================================

def _u8_frames_to_tensor(frames: List[np.ndarray]) -> torch.Tensor:
    """
    List[[H,W,3] uint8 RGB] -> [T,3,H,W] float32, 0~1, CPU。
    """
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def _mask_frames_to_tensor(masks: List[np.ndarray]) -> torch.Tensor:
    """
    List[[H,W] uint8 0/255] -> [T,1,H,W] float32, 0/1, CPU。
    """
    arr = np.stack([(m > 0).astype(np.float32) for m in masks], axis=0)
    return torch.from_numpy(arr[:, None]).contiguous()



def _rgb_tensor_to_uint8_frames(rgb_clip: torch.Tensor) -> List[np.ndarray]:
    """
    Dataset rgb clip -> List[np.ndarray RGB uint8].

    输入支持：
        rgb_clip: [T,3,H,W]，通常来自 OpenVidVideoDataset，范围 0~255。
    输出：
        raw_frames_rgb: List[[H,W,3] uint8 RGB]
    """
    if rgb_clip.ndim != 4 or rgb_clip.shape[1] != 3:
        raise ValueError(f"Expected rgb_clip [T,3,H,W], got {tuple(rgb_clip.shape)}")
    rgb_cpu = rgb_clip.detach().cpu().float().clamp(0, 255)
    arr = rgb_cpu.permute(0, 2, 3, 1).numpy().astype(np.uint8)
    return [arr[i].copy() for i in range(arr.shape[0])]


def _normalize_dataset_rgb_for_depth(rgb_clip: torch.Tensor) -> torch.Tensor:
    """
    OpenVidVideoDataset 返回的 rgb 是 [T,3,H,W]、0~255。
    深度模型需要和训练阶段一致的 ImageNet normalization。
    """
    if rgb_clip.ndim != 4 or rgb_clip.shape[1] != 3:
        raise ValueError(f"Expected rgb_clip [T,3,H,W], got {tuple(rgb_clip.shape)}")
    device = rgb_clip.device
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (rgb_clip.float() / 255.0 - mean) / std


@torch.inference_mode()
def prepare_r2l2r_from_rgb_clip(
    args,
    rgb_clip: torch.Tensor,
    right_model: torch.nn.Module,
    left_model: torch.nn.Module,
    device: torch.device,
):
    """
    从 DataLoader 提供的一个 clip 直接构造训练样本，不再每 step 打开视频随机 seek。

    输入：
        rgb_clip: [T,3,H,W]，OpenVidVideoDataset 输出，范围 0~255。

    流程：
        R_gt(rgb_clip) -> depth_R -> L_dibr -> depth_L -> R_roundtrip
        target_mask_R = project(gradient_x(depth_L) < threshold) to R view
        context_mask_R = dilate(target_mask_R)
    """
    rgb_clip = rgb_clip.to(device, non_blocking=True).float()
    if rgb_clip.shape[0] != args.clip_length:
        raise ValueError(f"Expected clip length {args.clip_length}, got {rgb_clip.shape[0]}")

    raw_frames_r_gt = _rgb_tensor_to_uint8_frames(rgb_clip)
    preprocessed_r_gt = _normalize_dataset_rgb_for_depth(rgb_clip)

    fx = None if args.fx <= 0 else args.fx
    fy = None if args.fy <= 0 else args.fy
    cx = None if args.cx <= 0 else args.cx
    cy = None if args.cy <= 0 else args.cy

    # 1. R_gt -> depth_R
    depth_r = infer_depths_from_preprocessed(
        model=right_model,
        preprocessed_frames=preprocessed_r_gt,
        args=args,
        device=device,
        label="R->L depth_R from dataloader R_gt",
    )

    # 2. R_gt -> L_dibr
    left_frames, _ = render_frames_from_depths_memory(
        raw_frames_rgb=raw_frames_r_gt,
        depths=depth_r,
        device=device,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=-args.baseline,
        near=args.near,
        far=args.far,
        enable_depth_face_cut=args.enable_depth_face_cut,
        depth_edge_ratio=args.depth_edge_ratio,
        depth_edge_abs=None if args.depth_edge_abs <= 0 else args.depth_edge_abs,
        enable_hole_inpaint=not args.disable_hole_inpaint,
        inpaint_radius=args.inpaint_radius,
        return_projected_mask=False,
        label="R->L render L_dibr",
        verbose=getattr(args, "verbose", False),
    )

    # 3. L_dibr -> depth_L
    preprocessed_l = preprocess_rgb_frames_sequence(
        frames_rgb=left_frames,
        input_size=args.input_size,
    )
    depth_l = infer_depths_from_preprocessed(
        model=left_model,
        preprocessed_frames=preprocessed_l,
        args=args,
        device=device,
        label="L->R depth_L from L_dibr",
    )

    # 4. L_dibr -> R_roundtrip，同时按 M2SVid mask 逻辑导出 target_mask_R：
    #    在 source view 的 depth_L 上取 gradient_x < threshold，
    #    可选膨胀后作为 extra_mask_texture 跟随 mesh 投影到右目视角。
    roundtrip_right_frames, projected_target_masks = render_frames_from_depths_memory(
        raw_frames_rgb=left_frames,
        depths=depth_l,
        device=device,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=args.baseline,
        near=args.near,
        far=args.far,
        enable_depth_face_cut=args.enable_depth_face_cut,
        depth_edge_ratio=args.depth_edge_ratio,
        depth_edge_abs=None if args.depth_edge_abs <= 0 else args.depth_edge_abs,
        enable_hole_inpaint=not args.disable_hole_inpaint,
        inpaint_radius=args.inpaint_radius,
        mask_depths=depth_l,
        gradient_left_threshold=args.gradient_left_threshold,
        gradient_mask_dilate=args.target_mask_dilate,
        return_projected_mask=True,
        label="L->R render R_roundtrip and project target_mask_R",
        verbose=getattr(args, "verbose", False),
    )

    # 5. target/context mask
    target_mask = _mask_frames_to_tensor(projected_target_masks)
    context_mask = build_context_masks_torch(
        target_masks=target_mask,
        dilate_kernel=args.context_dilate,
    )
    depth_r_roundtrip = None

    # Dataset rgb_clip 本身就是 R_gt；这里转成 CPU tensor，保持和旧训练逻辑一致。
    r_gt = (rgb_clip.detach().cpu().float().clamp(0, 255) / 255.0).contiguous()
    l_dibr = _u8_frames_to_tensor(left_frames)
    r_roundtrip = _u8_frames_to_tensor(roundtrip_right_frames)
    r_roundtrip_input = r_roundtrip * context_mask

    return {
        "r_gt": r_gt,
        "l_dibr": l_dibr,
        "r_roundtrip": r_roundtrip,
        "r_roundtrip_input": r_roundtrip_input,
        "target_mask_r": target_mask,
        "context_mask_r": context_mask,
        "depth_r": depth_r,
        "depth_l": depth_l,
        "depth_r_roundtrip": depth_r_roundtrip,
        "fps": 0.0,
        "clip_start": -1,
    }


@torch.inference_mode()
def prepare_r2l2r_one_clip(
    args,
    right_model: Optional[torch.nn.Module] = None,
    left_model: Optional[torch.nn.Module] = None,
    device: Optional[torch.device] = None,
):
    """
    构造一个训练 clip：
        R_gt(input clip) -> L_dibr -> R_roundtrip
        target_mask_R = project(gradient_x(depth_L) < threshold) to R view
        context_mask_R = dilate(target_mask_R)

    优化点：
      - right_model / left_model 从外部传入并常驻，避免每个 clip 重复 load checkpoint；
      - right_model 在第 1 和第 5 阶段复用；
      - 不再频繁 empty_cache；
      - 全流程 inference_mode。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if getattr(args, "verbose", False):
        pass
        pass

    raw_frames_r_gt, preprocessed_r_gt, fps = read_video_clip(
        video_path=args.input_video,
        input_size=args.input_size,
        clip_start=args.clip_start,
        clip_length=args.clip_length,
    )

    fx = None if args.fx <= 0 else args.fx
    fy = None if args.fy <= 0 else args.fy
    cx = None if args.cx <= 0 else args.cx
    cy = None if args.cy <= 0 else args.cy

    own_right_model = False
    own_left_model = False
    if right_model is None:
        right_model = load_student_model(
            checkpoint_path=args.right_checkpoint,
            device=device,
            encoder=args.encoder,
            fp16=args.fp16,
            fp16_decoder_checkpoint=args.right_decoder_checkpoint,
        )
        own_right_model = True
    if left_model is None:
        left_model = load_student_model(
            checkpoint_path=args.left_checkpoint,
            device=device,
            encoder=args.encoder,
            fp16=args.fp16,
            fp16_decoder_checkpoint=args.left_decoder_checkpoint,
        )
        own_left_model = True

    # 1. R_gt -> depth_R
    depth_r = infer_depths_from_preprocessed(
        model=right_model,
        preprocessed_frames=preprocessed_r_gt,
        args=args,
        device=device,
        label="R->L depth_R from input R_gt",
    )

    # 2. R_gt -> L_dibr
    left_frames, _ = render_frames_from_depths_memory(
        raw_frames_rgb=raw_frames_r_gt,
        depths=depth_r,
        device=device,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=-args.baseline,
        near=args.near,
        far=args.far,
        enable_depth_face_cut=args.enable_depth_face_cut,
        depth_edge_ratio=args.depth_edge_ratio,
        depth_edge_abs=None if args.depth_edge_abs <= 0 else args.depth_edge_abs,
        enable_hole_inpaint=not args.disable_hole_inpaint,
        inpaint_radius=args.inpaint_radius,
        return_projected_mask=False,
        label="R->L render L_dibr",
        verbose=getattr(args, "verbose", False),
    )

    # 3. L_dibr -> depth_L
    preprocessed_l = preprocess_rgb_frames_sequence(
        frames_rgb=left_frames,
        input_size=args.input_size,
    )
    depth_l = infer_depths_from_preprocessed(
        model=left_model,
        preprocessed_frames=preprocessed_l,
        args=args,
        device=device,
        label="L->R depth_L from L_dibr",
    )

    # 4. L_dibr -> R_roundtrip，同时按 M2SVid mask 逻辑导出 target_mask_R：
    #    在 source view 的 depth_L 上取 gradient_x < threshold，
    #    可选膨胀后作为 extra_mask_texture 跟随 mesh 投影到右目视角。
    roundtrip_right_frames, projected_target_masks = render_frames_from_depths_memory(
        raw_frames_rgb=left_frames,
        depths=depth_l,
        device=device,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        baseline=args.baseline,
        near=args.near,
        far=args.far,
        enable_depth_face_cut=args.enable_depth_face_cut,
        depth_edge_ratio=args.depth_edge_ratio,
        depth_edge_abs=None if args.depth_edge_abs <= 0 else args.depth_edge_abs,
        enable_hole_inpaint=not args.disable_hole_inpaint,
        inpaint_radius=args.inpaint_radius,
        mask_depths=depth_l,
        gradient_left_threshold=args.gradient_left_threshold,
        gradient_mask_dilate=args.target_mask_dilate,
        return_projected_mask=True,
        label="L->R render R_roundtrip and project target_mask_R",
        verbose=getattr(args, "verbose", False),
    )

    # 5. target/context mask
    target_mask = _mask_frames_to_tensor(projected_target_masks)  # [T,1,H,W], CPU
    context_mask = build_context_masks_torch(
        target_masks=target_mask,
        dilate_kernel=args.context_dilate,
    )  # [T,1,H,W], CPU
    depth_r_roundtrip = None

    r_gt = _u8_frames_to_tensor(raw_frames_r_gt)
    l_dibr = _u8_frames_to_tensor(left_frames)
    r_roundtrip = _u8_frames_to_tensor(roundtrip_right_frames)
    r_roundtrip_input = r_roundtrip * context_mask

    out = {
        "r_gt": r_gt,
        "l_dibr": l_dibr,
        "r_roundtrip": r_roundtrip,
        "r_roundtrip_input": r_roundtrip_input,
        "target_mask_r": target_mask,
        "context_mask_r": context_mask,
        "depth_r": depth_r,
        "depth_l": depth_l,
        "depth_r_roundtrip": depth_r_roundtrip,
        "fps": fps,
        "clip_start": args.clip_start,
    }

    if getattr(args, "verbose", False):
        pass
        for k, v in out.items():
            if torch.is_tensor(v):
                pass
            else:
                pass

    if own_right_model:
        del right_model
    if own_left_model:
        del left_model

    return out


# ============================================================
# 16. UNet 训练逻辑：temporal stack 输入 + 光流时序损失
# ============================================================

def build_temporal_stack(x: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """
    将逐帧输入 [T,C,H,W] 扩展为邻帧通道堆叠输入 [T,C*(2r+1),H,W]。

    例如 radius=1 时，第 t 帧输入为 [t-1, t, t+1] 三帧的通道拼接；
    边界帧用首/尾帧复制补齐。
    """
    if radius <= 0:
        return x
    if x.ndim != 4:
        raise ValueError(f"Expected x [T,C,H,W], got {tuple(x.shape)}")

    T = x.shape[0]
    idx_base = torch.arange(T, device=x.device)
    xs = []
    for dt in range(-radius, radius + 1):
        idx = (idx_base + dt).clamp(0, T - 1)
        xs.append(x.index_select(0, idx))
    return torch.cat(xs, dim=1)


def load_gmflow_model(args, device: torch.device) -> Optional[nn.Module]:
    """
    加载 GMFlow，仅用于提供固定光流监督，不参与训练。
    """
    if getattr(args, "flow_temp_weight", 0.0) <= 0:
        return None

    checkpoint = getattr(args, "gmflow_checkpoint", "")
    if not checkpoint:
        raise ValueError("flow_temp_weight > 0, but gmflow_checkpoint is empty")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"GMFlow checkpoint not found: {checkpoint}")

    try:
        from gmflow.gmflow import GMFlow
    except ImportError:
        gmflow_root = os.path.join(CURRENT_DIR, "gmflow")
        if gmflow_root not in sys.path:
            sys.path.append(gmflow_root)
        try:
            from gmflow import GMFlow
        except ImportError:
            from gmflow.gmflow import GMFlow

    flow_model = GMFlow(
        feature_channels=128,
        num_scales=1,
        upsample_factor=8,
        num_head=1,
        attention_type="swin",
        ffn_dim_expansion=4,
        num_transformer_layers=6,
    ).to(device)

    weights = torch.load(checkpoint, map_location="cpu")
    flow_model.load_state_dict(weights["model"] if "model" in weights else weights, strict=True)
    flow_model.eval()
    for p in flow_model.parameters():
        p.requires_grad_(False)
    return flow_model


@torch.inference_mode()
def estimate_gmflow_bidir(
    flow_model: nn.Module,
    rgb: torch.Tensor,
    size_hw: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    用 GMFlow 估计相邻帧双向光流。

    rgb: [T,3,H,W], 0~255，符合 GMFlow.forward() 内部 normalize_img 的输入尺度
    return:
        flow_fwd: [T-1,2,H,W], prev -> curr
        flow_bwd: [T-1,2,H,W], curr -> prev
    """
    if rgb.ndim != 4 or rgb.shape[0] < 2:
        raise ValueError(f"Expected rgb [T,3,H,W] with T>=2, got {tuple(rgb.shape)}")

    prev_rgb = rgb[:-1].contiguous()
    curr_rgb = rgb[1:].contiguous()
    num_pairs = prev_rgb.shape[0]

    orig_h, orig_w = prev_rgb.shape[-2:]

    # GMFlow 使用 attn_splits=2 时，feature map 的 H/W 需要能被 2 整除。
    # GMFlow backbone 通常下采样 8 倍，所以输入 H/W 最好 pad 到 16 的倍数。
    pad_h = (16 - orig_h % 16) % 16
    pad_w = (16 - orig_w % 16) % 16

    if pad_h > 0 or pad_w > 0:
        # F.pad 的顺序是 left, right, top, bottom
        pad = (0, pad_w, 0, pad_h)

        # replicate 比 zero padding 更稳，不会在边界引入黑边光流
        prev_rgb_in = F.pad(prev_rgb, pad, mode="replicate")
        curr_rgb_in = F.pad(curr_rgb, pad, mode="replicate")
    else:
        prev_rgb_in = prev_rgb
        curr_rgb_in = curr_rgb

    results_dict = flow_model(
        prev_rgb_in,
        curr_rgb_in,
        attn_splits_list=[2],
        corr_radius_list=[-1],
        prop_radius_list=[-1],
        pred_bidir_flow=True,
    )

    final_flow = results_dict["flow_preds"][-1]

    if final_flow.shape[0] < 2 * num_pairs:
        raise RuntimeError(
            f"GMFlow pred_bidir_flow=True should return at least {2*num_pairs} flows, "
            f"got {tuple(final_flow.shape)}"
        )

    flow_fwd = final_flow[:num_pairs]
    flow_bwd = final_flow[num_pairs:2 * num_pairs]

    # 去掉 padding 区域，回到原图尺寸
    flow_fwd = flow_fwd[..., :orig_h, :orig_w]
    flow_bwd = flow_bwd[..., :orig_h, :orig_w]

    out_h, out_w = size_hw
    flow_h, flow_w = flow_fwd.shape[-2], flow_fwd.shape[-1]

    if (flow_h, flow_w) != (out_h, out_w):
        flow_fwd = F.interpolate(
            flow_fwd,
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )
        flow_bwd = F.interpolate(
            flow_bwd,
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )

        flow_fwd[:, 0] *= (out_w / float(flow_w))
        flow_bwd[:, 0] *= (out_w / float(flow_w))
        flow_fwd[:, 1] *= (out_h / float(flow_h))
        flow_bwd[:, 1] *= (out_h / float(flow_h))

    return flow_fwd.detach(), flow_bwd.detach()


def flow_warp(x: torch.Tensor, flow: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    backward warp: output(p) = x(p + flow(p))。

    x:    [N,C,H,W]
    flow: [N,2,H,W]，单位为像素，flow[:,0] 是 x 方向，flow[:,1] 是 y 方向。
    return:
        warped: [N,C,H,W]
        valid:  [N,1,H,W]
    """
    if x.ndim != 4 or flow.ndim != 4:
        raise ValueError(f"Expected x/flow 4D, got x={tuple(x.shape)}, flow={tuple(flow.shape)}")
    N, C, H, W = x.shape
    if flow.shape[0] != N or flow.shape[1] != 2 or flow.shape[-2:] != (H, W):
        raise ValueError(f"Shape mismatch: x={tuple(x.shape)}, flow={tuple(flow.shape)}")

    yy, xx = torch.meshgrid(
        torch.arange(H, device=x.device, dtype=x.dtype),
        torch.arange(W, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    grid_x = xx.unsqueeze(0) + flow[:, 0]
    grid_y = yy.unsqueeze(0) + flow[:, 1]

    valid = (grid_x >= 0) & (grid_x <= W - 1) & (grid_y >= 0) & (grid_y <= H - 1)
    grid_x = 2.0 * grid_x / max(W - 1, 1) - 1.0
    grid_y = 2.0 * grid_y / max(H - 1, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)

    warped = F.grid_sample(
        x,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return warped, valid.unsqueeze(1).to(dtype=x.dtype)


def masked_flow_temporal_loss(
    final: torch.Tensor,
    target_mask: torch.Tensor,
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    光流时序一致性损失，只在 target_mask 限定的修复区域内约束。

    final:       [T,3,H,W]
    target_mask: [T,1,H,W]
    flow_fwd:    [T-1,2,H,W], prev -> curr
    flow_bwd:    [T-1,2,H,W], curr -> prev

    使用双向约束：
      1. 用 backward flow 将 prev final warp 到 curr，再和 curr final 比较，乘 curr target_mask；
      2. 用 forward flow 将 curr final warp 到 prev，再和 prev final 比较，乘 prev target_mask。
    """
    if final.shape[0] < 2:
        return final.new_tensor(0.0)

    prev = final[:-1]
    curr = final[1:]
    mask_prev = target_mask[:-1].float()
    mask_curr = target_mask[1:].float()

    flow_fwd = flow_fwd.to(device=final.device, dtype=final.dtype)
    flow_bwd = flow_bwd.to(device=final.device, dtype=final.dtype)

    prev_to_curr, valid_curr = flow_warp(prev, flow_bwd)
    curr_to_prev, valid_prev = flow_warp(curr, flow_fwd)

    loss_curr_map = torch.abs(curr - prev_to_curr) * mask_curr * valid_curr
    loss_prev_map = torch.abs(prev - curr_to_prev) * mask_prev * valid_prev

    denom_curr = (mask_curr * valid_curr).sum() * final.shape[1]
    denom_prev = (mask_prev * valid_prev).sum() * final.shape[1]
    denom = denom_curr + denom_prev + eps

    return (loss_curr_map.sum() + loss_prev_map.sum()) / denom

class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class MaskedResidualUNet(nn.Module):
    """
    训练输入:
        x = cat([
            r_roundtrip * context_mask_R,  # 3 channels
            target_mask_R,                 # 1 channel
            context_mask_R,                # 1 channel
        ], dim=1)

    输出:
        residual_rgb: [N,3,H,W]

    最终合成:
        final = r_roundtrip + residual_rgb * target_mask_R
    """
    def __init__(self, in_channels: int = 5, out_channels: int = 3, base_channels: int = 32):
        super().__init__()
        c = base_channels
        self.inc = DoubleConv(in_channels, c)
        self.down1 = DownBlock(c, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.down3 = DownBlock(c * 4, c * 8)
        self.mid = DownBlock(c * 8, c * 16)

        self.up3 = UpBlock(c * 16, c * 8, c * 8)
        self.up2 = UpBlock(c * 8, c * 4, c * 4)
        self.up1 = UpBlock(c * 4, c * 2, c * 2)
        self.up0 = UpBlock(c * 2, c, c)

        self.out = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x):
        e0 = self.inc(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        m = self.mid(e3)

        d3 = self.up3(m, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        d0 = self.up0(d1, e0)
        return self.out(d0)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
    """
    pred/target: [T,3,H,W]
    mask: [T,1,H,W]
    """
    mask = mask.float()
    loss_map = torch.abs(pred - target) * mask
    denom = mask.sum() * pred.shape[1] + eps
    return loss_map.sum() / denom


def masked_charbonnier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    charbonnier_eps: float = 1e-3,
    eps: float = 1e-6,
):
    """
    pred/target: [T,3,H,W]
    mask: [T,1,H,W]
    """
    mask = mask.float()
    loss_map = torch.sqrt((pred - target) ** 2 + charbonnier_eps ** 2) * mask
    denom = mask.sum() * pred.shape[1] + eps
    return loss_map.sum() / denom




def masked_ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    window_size: int = 11,
    eps: float = 1e-6,
):
    """
    pred/target: [T,3,H,W], 0~1
    mask: [T,1,H,W], 0/1

    用 SSIM 约束局部结构相似性。这里推荐用 context_mask，
    因为 SSIM 是窗口型损失，只在很窄的 target_mask 内算会不稳定。
    """
    mask = mask.float()
    loss_map = kornia.losses.ssim_loss(
        pred,
        target,
        window_size=window_size,
        reduction="none",
    )
    loss_map = loss_map * mask
    denom = mask.sum() * pred.shape[1] + eps
    return loss_map.sum() / denom


def masked_gradient_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
):
    """
    pred/target: [T,3,H,W], 0~1
    mask: [T,1,H,W], 0/1

    Sobel/空间梯度损失，约束边缘和纹理结构。
    """
    mask = mask.float()
    pred_gray = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
    target_gray = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]

    pred_grad = kornia.filters.spatial_gradient(pred_gray).squeeze(1)      # [T,2,H,W]
    target_grad = kornia.filters.spatial_gradient(target_gray).squeeze(1)  # [T,2,H,W]

    loss_map = torch.abs(pred_grad - target_grad) * mask
    denom = mask.sum() * 2.0 + eps
    return loss_map.sum() / denom


def residual_context_zero_loss(
    residual: torch.Tensor,
    target_mask: torch.Tensor,
    context_mask: torch.Tensor,
    eps: float = 1e-6,
):
    """
    约束 context_mask - target_mask 的过渡区域 residual 接近 0。
    这可以减少 target_mask 边界处 residual 突然截断造成的接缝。
    """
    transition_mask = (context_mask.float() - target_mask.float()).clamp(0.0, 1.0)
    loss_map = torch.abs(residual) * transition_mask
    denom = transition_mask.sum() * residual.shape[1] + eps
    return loss_map.sum() / denom

def count_video_frames(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def load_unet_checkpoint_if_needed(
    unet: nn.Module,
    optimizer: torch.optim.Optimizer,
    resume_path: str,
    device: torch.device,
):
    start_step = 0
    if not resume_path:
        return start_step

    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"UNet checkpoint not found: {resume_path}")

    ckpt = torch.load(resume_path, map_location=device)
    if "unet" in ckpt:
        unet.load_state_dict(ckpt["unet"], strict=True)
    else:
        unet.load_state_dict(ckpt, strict=True)

    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    start_step = int(ckpt.get("step", 0))
    pass
    return start_step


def save_unet_checkpoint(
    save_dir: str,
    step: int,
    unet: nn.Module,
    optimizer: torch.optim.Optimizer,
    args,
):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"unet_step_{step}.pth")
    torch.save(
        {
            "step": step,
            "unet": unet.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
        },
        path,
    )
    pass



# ============================================================
# 16. WanVace 训练逻辑：R2L2R 构造 + WanVace dense one-step LoRA loss
# ============================================================

WANVACE_TRAIN_HEIGHT = 576
WANVACE_TRAIN_WIDTH = 1024


def resize_clip_for_wanvace(
    rgb_01: torch.Tensor,
    mask_01: Optional[torch.Tensor] = None,
    size_hw: Tuple[int, int] = (WANVACE_TRAIN_HEIGHT, WANVACE_TRAIN_WIDTH),
):
    """
    将 R2L2R 构造出的 [T,3,H,W] 0~1 RGB 和 [T,1,H,W] 0/1 mask
    转成 WanVace 训练接口需要的：

        video: [3,T,576,1024], range [-1,1]
        mask:  [1,T,576,1024], range [0,1]

    注意：
      - RGB 用 bilinear resize；
      - mask 用 nearest resize；
      - 不在这里做 cat，WanVace.training_step 内部会按 VACE 逻辑把
        input_frames 与 input_masks 编码成 vace_context。
    """
    if rgb_01.ndim != 4 or rgb_01.shape[1] != 3:
        raise ValueError(f"Expected rgb_01 [T,3,H,W], got {tuple(rgb_01.shape)}")
    rgb_01 = rgb_01.float().clamp(0.0, 1.0)
    rgb_rs = F.interpolate(rgb_01, size=size_hw, mode="bilinear", align_corners=False)
    video = rgb_rs.mul(2.0).sub(1.0).permute(1, 0, 2, 3).contiguous()

    if mask_01 is None:
        return video

    if mask_01.ndim != 4 or mask_01.shape[1] != 1:
        raise ValueError(f"Expected mask_01 [T,1,H,W], got {tuple(mask_01.shape)}")
    mask_01 = (mask_01.float() > 0.5).float()
    mask_rs = F.interpolate(mask_01, size=size_hw, mode="nearest")
    mask = mask_rs.permute(1, 0, 2, 3).contiguous().clamp(0.0, 1.0)
    return video, mask


def import_wanvace_trainer_class(module_name: str = "wan.vace"):
    """
    默认直接从 wan.vace 调取 WanVaceDenseOneStepTrainer。
    如果你的工程中模块路径不同，可以通过 --wanvace_module 覆盖。
    """
    module = importlib.import_module(module_name)
    if not hasattr(module, "WanVaceDenseOneStepTrainer"):
        raise AttributeError(
            f"{module_name} does not define WanVaceDenseOneStepTrainer. "
            "Please check wan.vace or pass --wanvace_module."
        )
    return getattr(module, "WanVaceDenseOneStepTrainer")


def load_wanvace_config(args):
    """
    加载 WanVace 配置对象。

    支持两种方式：
      1. --wanvace_config_path /path/to/config.py
      2. --wanvace_config_module package.config --wanvace_config_name config

    配置对象需要包含 WanVaceDenseOneStepTrainer 初始化所需字段，
    例如 num_train_timesteps、param_dtype、t5_dtype、vae_stride、patch_size 等。
    """
    if getattr(args, "wanvace_config_path", ""):
        cfg_path = os.path.abspath(args.wanvace_config_path)
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"WanVace config path not found: {cfg_path}")
        spec = importlib.util.spec_from_file_location("wanvace_user_config", cfg_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
    else:
        if not getattr(args, "wanvace_config_module", ""):
            raise ValueError(
                "WanVace training requires --wanvace_config_module or --wanvace_config_path"
            )
        module = importlib.import_module(args.wanvace_config_module)

    name = getattr(args, "wanvace_config_name", "config")
    if hasattr(module, name):
        return getattr(module, name)
    if hasattr(module, "cfg"):
        return getattr(module, "cfg")
    if hasattr(module, "CONFIG"):
        return getattr(module, "CONFIG")
    raise AttributeError(
        f"Cannot find config object {name!r} in WanVace config module/path."
    )


def save_wanvace_checkpoint(trainer, save_dir: str, step: int, optimizer, args):
    """只保存 WanVace 可训练参数：LoRA + 可选 VACE 条件层。"""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"wanvace_step_{step}.pth")
    extra = {
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    # WanVaceDenseOneStepTrainer 自带 trainable-only 保存接口。
    if hasattr(trainer, "save_trainable_checkpoint"):
        trainer.save_trainable_checkpoint(path, step=step, extra=extra)
    else:
        torch.save(
            {
                "step": step,
                "trainable": trainer.get_trainable_state_dict(),
                "extra": extra,
            },
            path,
        )
    return path


def load_wanvace_checkpoint_if_needed(trainer, optimizer, resume_path: str, device: torch.device) -> int:
    if not resume_path:
        return 0
    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"WanVace checkpoint not found: {resume_path}")
    ckpt = torch.load(resume_path, map_location="cpu")
    if hasattr(trainer, "load_trainable_checkpoint"):
        trainer.load_trainable_checkpoint(resume_path, strict=False)
    elif isinstance(ckpt, dict) and "trainable" in ckpt:
        trainer.load_trainable_state_dict(ckpt["trainable"], strict=False)
    else:
        trainer.load_trainable_state_dict(ckpt, strict=False)

    if isinstance(ckpt, dict):
        extra = ckpt.get("extra", {}) or {}
        if optimizer is not None and isinstance(extra, dict) and "optimizer" in extra:
            optimizer.load_state_dict(extra["optimizer"])
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)
        return int(ckpt.get("step", 0) or 0)
    return 0



def force_trainable_parameters_fp32(module: nn.Module):
    """
    Keep trainable parameters, especially LoRA and optional VACE condition layers,
    in fp32 master-weight form.

    Wan/VACE commonly runs the forward path under bf16 autocast. Optimizing bf16
    parameters directly together with fp16-style GradScaler is unstable and can
    produce unnecessary dtype/scale conflicts. This function only changes the
    storage dtype of trainable parameters; frozen base weights keep their original
    dtype.
    """
    converted = []
    for name, p in module.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
            if p.grad is not None:
                p.grad.data = p.grad.data.float()
            converted.append(name)
    if converted:
        print(f"[WanVace] converted {len(converted)} trainable parameters to fp32")
    else:
        print("[WanVace] all trainable parameters are already fp32")
    return converted


def backward_loss(loss: torch.Tensor, optimizer: torch.optim.Optimizer, scaler, use_grad_scaler: bool):
    """Backward wrapper: normal backward for bf16/autocast training, GradScaler only when explicitly enabled."""
    if use_grad_scaler:
        scaler.scale(loss).backward()
    else:
        loss.backward()


def optimizer_step(optimizer: torch.optim.Optimizer, scaler, use_grad_scaler: bool):
    """Optimizer step wrapper matching backward_loss()."""
    if use_grad_scaler:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

def summarize_trainable(model, max_names=40):
    groups = {}
    names = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        names.append(name)
        # 按关键字归类
        if "lora" in name.lower():
            key = "lora"
        elif "vace" in name.lower():
            key = "vace"
        else:
            key = "other"
        groups[key] = groups.get(key, 0) + p.numel()

    print("== trainable param groups ==")
    for k, v in groups.items():
        print(f"  {k:8s}: {v/1e6:.4f}M")
    print(f"  module count (trainable tensors): {len(names)}")
    print("== sample names ==")
    for n in names[:max_names]:
        print("   ", n)
    if len(names) > max_names:
        print(f"   ... and {len(names)-max_names} more")

def train_wanvace(args):
    """
    用 WanVace dense one-step LoRA 替代原 UNet 残差训练。

    数据构造仍沿用原 R -> L -> R：
        R_gt        : 真实右目视频
        R_roundtrip : 渲染/回投得到的右目视频
        target_mask : 需要修复的 projected M2SVid-style mask

    然后统一 resize 到 1024x576，并按 WanVace.training_step 逻辑输入：
        input_frames  = [R_roundtrip_1024x576]，shape [3,5,576,1024]，range [-1,1]
        input_masks   = [target_mask_1024x576]，shape [1,5,576,1024]，range [0,1]
        target_frames = [R_gt_1024x576]，shape [3,5,576,1024]，range [-1,1]

    loss 直接使用 WanVace 返回的 out["loss"]。
    """
    cudnn.enabled = True
    cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    right_model = load_student_model(
        checkpoint_path=args.right_checkpoint,
        device=device,
        encoder=args.encoder,
        fp16=args.fp16,
        fp16_decoder_checkpoint=args.right_decoder_checkpoint,
    )
    left_model = load_student_model(
        checkpoint_path=args.left_checkpoint,
        device=device,
        encoder=args.encoder,
        fp16=args.fp16,
        fp16_decoder_checkpoint=args.left_decoder_checkpoint,
    )

    right_model.eval()
    left_model.eval()
    for p in right_model.parameters():
        p.requires_grad_(False)
    for p in left_model.parameters():
        p.requires_grad_(False)

    WanVaceTrainer = import_wanvace_trainer_class(args.wanvace_module)
    wanvace_config = load_wanvace_config(args)

    trainer = WanVaceTrainer(
        config=wanvace_config,
        checkpoint_dir=args.wanvace_checkpoint_dir,
        device_id=args.wanvace_device_id,
        lora_rank=args.wanvace_lora_rank,
        lora_alpha=args.wanvace_lora_alpha,
        lora_dropout=args.wanvace_lora_dropout,
        train_attention_lora=args.wanvace_train_attention_lora,
        train_ffn_lora=args.wanvace_train_ffn_lora,
        train_vace_condition_layers=args.wanvace_train_vace_condition_layers,
        empty_prompt="",
        one_step_shift=args.wanvace_one_step_shift,
        one_step_timestep=args.wanvace_one_step_timestep if args.wanvace_one_step_timestep >= 0 else None,
        timestep_sampling=args.wanvace_timestep_sampling,
        timestep_logit_mean=args.wanvace_timestep_logit_mean,
        timestep_logit_std=args.wanvace_timestep_logit_std,
        timestep_uniform_mix=args.wanvace_timestep_uniform_mix,
    )

    print_vace_weight_stats(trainer.model)

    # Make sure LoRA modules injected inside wan.vace are on the expected
    # device, then keep trainable parameters as fp32 master weights. The forward
    # path can still use WanVace internal bf16/fp16 autocast.
    trainer.model.to(device)
    trainer.model.gradient_checkpointing = True
    force_trainable_parameters_fp32(trainer.model)

    summarize_trainable(trainer.model)

    optimizer = torch.optim.AdamW(
        trainer.trainable_parameters(),
        lr=args.wanvace_lr,
        weight_decay=args.wanvace_weight_decay,
    )

    start_step = load_wanvace_checkpoint_if_needed(
        trainer=trainer,
        optimizer=optimizer,
        resume_path=args.resume_wanvace,
        device=device,
    )

    # WanVace.training_step already runs the model forward under torch.amp.autocast.
    # For bf16 training, GradScaler is unnecessary and can be harmful. Keep it off
    # by default; enable only explicitly with --wanvace_grad_scaler, mainly for fp16.
    use_grad_scaler = bool(args.wanvace_grad_scaler and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    dataset = OpenVidVideoDataset(
        data_root=args.data_root,
        clip_length=args.clip_length,
        input_size=args.input_size,
        subtitle_metadata_path=args.subtitle_metadata_path if args.subtitle_metadata_path else None,
        subtitle_prob=args.subtitle_prob,
        clean_only=CLEAN_ONLY,
        logo_dir=args.logo_dir if args.logo_dir else None,
        logo_prob=args.logo_prob,
        logo_min_width_ratio=args.logo_min_width_ratio,
        logo_max_width_ratio=args.logo_max_width_ratio,
        logo_max_height_ratio=args.logo_max_height_ratio,
        logo_margin_ratio=args.logo_margin_ratio,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    global_step = start_step
    epoch = 0
    skipped_clips = 0

    pbar = tqdm(
        total=args.total_steps,
        initial=global_step,
        desc="WanVace train",
        unit="step",
        dynamic_ncols=True,
        smoothing=0.05,
    )

    try:
        while global_step < args.total_steps:
            for batch_data in dataloader:
                if global_step >= args.total_steps:
                    break

                rgb_batch = batch_data["rgb"]
                if rgb_batch.ndim != 5:
                    raise ValueError(f"Expected batch_data['rgb'] [B,T,3,H,W], got {tuple(rgb_batch.shape)}")

                batch_loss_for_log = 0.0
                batch_x0_for_log = 0.0
                batch_v_for_log = 0.0
                batch_valid_for_log = 0.0
                used_clips = 0
                loss_sum_for_backward = None

                optimizer.zero_grad(set_to_none=True)

                for b in range(rgb_batch.shape[0]):
                    with torch.inference_mode():
                        sample = prepare_r2l2r_from_rgb_clip(
                            args,
                            rgb_clip=rgb_batch[b],
                            right_model=right_model,
                            left_model=left_model,
                            device=device,
                        )

                    # 原 sample 是 [T,3,H,W] 0~1 和 [T,1,H,W] 0/1。
                    r_gt = sample["r_gt"].to(device, non_blocking=True).float()
                    r_rendered = sample["r_roundtrip"].to(device, non_blocking=True).float()
                    target_mask = sample["target_mask_r"].to(device, non_blocking=True).float()

                    # WanVace 一次输入 9 帧；全局 CLIP_LENGTH 已改为 9，这里再兜底裁切。
                    wan_t = int(args.wanvace_num_frames)
                    r_gt = r_gt[:wan_t]
                    r_rendered = r_rendered[:wan_t]
                    target_mask = target_mask[:wan_t]
                    if r_gt.shape[0] < wan_t:
                        pad_n = wan_t - r_gt.shape[0]
                        r_gt = torch.cat([r_gt, r_gt[-1:].repeat(pad_n, 1, 1, 1)], dim=0)
                        r_rendered = torch.cat([r_rendered, r_rendered[-1:].repeat(pad_n, 1, 1, 1)], dim=0)
                        target_mask = torch.cat([target_mask, target_mask[-1:].repeat(pad_n, 1, 1, 1)], dim=0)

                    valid_pixels = float(target_mask.sum().item())
                    if valid_pixels < args.min_mask_pixels:
                        skipped_clips += 1
                        pbar.set_postfix(skip=skipped_clips, epoch=epoch, refresh=False)
                        continue

                    cond_video, repair_mask = resize_clip_for_wanvace(
                        r_rendered,
                        target_mask,
                        size_hw=(args.wanvace_height, args.wanvace_width),
                    )
                    target_video = resize_clip_for_wanvace(
                        r_gt,
                        mask_01=None,
                        size_hw=(args.wanvace_height, args.wanvace_width),
                    )

                    out = trainer.training_step(
                        input_frames=[cond_video],
                        input_masks=[repair_mask],
                        target_frames=[target_video],
                        input_ref_images=None,
                        context_scale=args.wanvace_context_scale,
                        latent_loss_type=args.wanvace_latent_loss_type,
                        compute_latent_loss=True,
                        decode_outputs=False,
                    )
                    if out.get("loss", None) is None:
                        raise RuntimeError("WanVace training_step returned loss=None; set compute_latent_loss=True")

                    loss = out["loss"]
                    # Do not divide by nominal batch size here: some clips may be skipped
                    # because their mask is too small. Accumulate real valid losses and
                    # divide once by actual used_clips before backward.
                    loss_sum_for_backward = loss if loss_sum_for_backward is None else (loss_sum_for_backward + loss)

                    batch_loss_for_log += float(loss.detach().item())
                    batch_x0_for_log += float(out.get("loss_x0", torch.tensor(0.0)).detach().item())
                    batch_v_for_log += float(out.get("loss_v", torch.tensor(0.0)).detach().item())
                    batch_valid_for_log += valid_pixels
                    used_clips += 1

                if used_clips == 0:
                    continue

                # Average by the number of actually valid clips, not by the nominal B.
                # This keeps gradient scale stable when some samples are skipped.
                loss_to_backward = loss_sum_for_backward / float(used_clips)
                backward_loss(loss_to_backward, optimizer, scaler, use_grad_scaler)

                if args.grad_clip > 0:
                    if use_grad_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainer.trainable_parameters(), max_norm=args.grad_clip)

                optimizer_step(optimizer, scaler, use_grad_scaler)

                global_step += 1

                denom = float(max(1, used_clips))
                pbar.update(1)
                pbar.set_postfix(
                    loss=f"{batch_loss_for_log / denom:.6f}",
                    x0=f"{batch_x0_for_log / denom:.6f}",
                    v=f"{batch_v_for_log / denom:.6f}",
                    valid=f"{batch_valid_for_log / denom:.0f}",
                    skip=skipped_clips,
                    epoch=epoch,
                    refresh=False,
                )

                if args.save_interval > 0 and global_step % args.save_interval == 0:
                    save_wanvace_checkpoint(
                        trainer=trainer,
                        save_dir=args.wanvace_save_dir,
                        step=global_step,
                        optimizer=optimizer,
                        args=args,
                    )

            epoch += 1
    finally:
        pbar.close()

    save_wanvace_checkpoint(
        trainer=trainer,
        save_dir=args.wanvace_save_dir,
        step=args.total_steps,
        optimizer=optimizer,
        args=args,
    )

    return trainer


def print_vace_weight_stats(model):
    print("== VACE loaded weight stats ==")
    names = [
        "vace_patch_embedding",
        "before_proj",
        "after_proj",
    ]

    count = 0
    zero_count = 0

    for name, p in model.named_parameters():
        if any(k in name for k in names):
            with torch.no_grad():
                mean = p.detach().float().abs().mean().item()
                maxv = p.detach().float().abs().max().item()

            print(f"{name:80s} shape={tuple(p.shape)} mean={mean:.8g} max={maxv:.8g}")

            count += 1
            if maxv == 0:
                zero_count += 1

    print(f"checked={count}, all-zero tensors={zero_count}")


# Backward-compatible entry name. --train_unet now launches WanVace training.
def train_unet(args):
    return train_wanvace(args)

def build_arg_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_video", type=str, default="")
    parser.add_argument("--right_checkpoint", type=str, required=True)
    parser.add_argument("--left_checkpoint", type=str, required=True)

    # Dataset / DataLoader training args. When --train_unet is used, samples are read from OpenVidVideoDataset instead of repeatedly seeking one input video.
    parser.add_argument("--logo_dir", type=str, default="")
    parser.add_argument("--logo_prob", type=float, default=0.0)
    parser.add_argument("--logo_min_width_ratio", type=float, default=0.04)
    parser.add_argument("--logo_max_width_ratio", type=float, default=0.10)
    parser.add_argument("--logo_max_height_ratio", type=float, default=0.10)
    parser.add_argument("--logo_margin_ratio", type=float, default=0.03)

    # depth 模型默认启用 fp16；需要全精度时传 --fp32。
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    parser.add_argument("--fp32", dest="fp16", action="store_false")
    parser.add_argument("--right_decoder_checkpoint", type=str, default="")
    parser.add_argument("--left_decoder_checkpoint", type=str, default="")

    parser.add_argument("--encoder", type=str, default="vits")
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--d_input_size", type=int, default=350)
    parser.add_argument("--clip_start", type=int, default=0)

    parser.add_argument("--fx", type=float, default=1920.0)
    parser.add_argument("--fy", type=float, default=1920.0)
    parser.add_argument("--cx", type=float, default=959.5)
    parser.add_argument("--cy", type=float, default=539.5)

    parser.add_argument("--baseline", type=float, default=0.06)
    parser.add_argument("--near", type=float, default=1.5)
    parser.add_argument("--far", type=float, default=20.0)

    parser.add_argument(
        "--enable_depth_face_cut",
        action="store_true",
        help="Enable depth discontinuity face cutting.",
    )
    parser.add_argument("--depth_edge_ratio", type=float, default=0.12)
    parser.add_argument("--depth_edge_abs", type=float, default=-1.0)
    parser.add_argument(
        "--disable_hole_inpaint",
        action="store_true",
        help="Disable cv2.inpaint for holes after mesh rendering.",
    )
    parser.add_argument("--inpaint_radius", type=int, default=3)

    parser.add_argument("--gradient_left_threshold", type=float, default=-0.04)
    parser.add_argument(
        "--target_mask_dilate",
        type=int,
        default=3,
        help="Optional dilation kernel for source gradient_left_mask before L->R projection. 0 disables dilation.",
    )
    parser.add_argument(
        "--context_dilate",
        type=int,
        default=41,
        help="Dilation kernel for context_mask_R generated from target_mask_R.",
    )

    # WanVace training args. Kept --train_unet as backward-compatible switch;
    # it now launches WanVace training instead of UNet training.
    parser.add_argument("--train_unet", action="store_true", help="Backward-compatible alias: train WanVace instead of UNet.")
    parser.add_argument("--train_wanvace", action="store_true", help="Train WanVace dense one-step LoRA model.")
    parser.add_argument("--wanvace_module", type=str, default="wan.vace")
    parser.add_argument("--wanvace_config_module", type=str, default="wan.configs.wan_t2v_1_3B")
    parser.add_argument("--wanvace_config_path", type=str, default="")
    parser.add_argument("--wanvace_config_name", type=str, default="t2v_1_3B")
    parser.add_argument("--wanvace_checkpoint_dir", type=str, default="./wan/checkpoints")
    parser.add_argument("--wanvace_device_id", type=int, default=0)
    parser.add_argument("--wanvace_num_frames", type=int, default=9)
    parser.add_argument("--wanvace_width", type=int, default=1024)
    parser.add_argument("--wanvace_height", type=int, default=576)
    parser.add_argument("--wanvace_lr", type=float, default=1e-4)
    parser.add_argument("--wanvace_weight_decay", type=float, default=1e-4)
    parser.add_argument("--resume_wanvace", type=str, default="")
    parser.add_argument("--wanvace_save_dir", type=str, default="./storage/zjh/checkpoints/wanvace_r2l2r")
    parser.add_argument("--wanvace_latent_loss_type", type=str, default="mse_v", choices=["mse_x0", "mse_v", "mse_x0_plus_v"])
    parser.add_argument("--wanvace_context_scale", type=float, default=1.0)
    parser.add_argument("--wanvace_one_step_shift", type=float, default=5.0)
    parser.add_argument("--wanvace_one_step_timestep", type=int, default=-1)
    parser.add_argument("--wanvace_timestep_sampling", type=str, default="logit_normal")
    parser.add_argument("--wanvace_timestep_logit_mean", type=float, default=1.0)
    parser.add_argument("--wanvace_timestep_logit_std", type=float, default=1.0)
    parser.add_argument("--wanvace_timestep_uniform_mix", type=float, default=0.05)
    parser.add_argument("--wanvace_lora_rank", type=int, default=8)
    parser.add_argument("--wanvace_lora_alpha", type=float, default=16.0)
    parser.add_argument("--wanvace_lora_dropout", type=float, default=0.0)
    parser.add_argument("--wanvace_train_attention_lora", action="store_true", default=True)
    parser.add_argument("--no_wanvace_train_attention_lora", dest="wanvace_train_attention_lora", action="store_false")
    parser.add_argument("--wanvace_train_ffn_lora", action="store_true", default=False)
    parser.add_argument("--wanvace_train_vace_condition_layers", action="store_true", default=True)
    parser.add_argument("--no_wanvace_train_vace_condition_layers", dest="wanvace_train_vace_condition_layers", action="store_false")
    parser.add_argument("--wanvace_amp", dest="wanvace_amp", action="store_true", default=True)
    parser.add_argument("--wanvace_fp32", dest="wanvace_amp", action="store_false")
    parser.add_argument(
        "--wanvace_grad_scaler",
        action="store_true",
        default=False,
        help="Enable torch.cuda.amp.GradScaler explicitly. Default False because WanVace usually uses bf16 autocast.",
    )
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--min_mask_pixels", type=float, default=16.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument(
        "--fixed_clip",
        action="store_true",
        help="Use --clip_start for every step. By default, random clip_start is sampled each step.",
    )
    parser.add_argument("--verbose", action="store_true")

    return parser



def apply_global_config_to_args(args):
    """
    把 DataLoader / 训练步数等配置统一从全局变量写入 args。
    这些参数不再从命令行接收，避免启动命令过长。
    """
    args.data_root = DATA_ROOT
    args.subtitle_metadata_path = SUBTITLE_METADATA_PATH
    args.subtitle_prob = SUBTITLE_PROB
    args.clip_length = CLIP_LENGTH
    args.batch_size = BATCH_SIZE
    args.num_workers = NUM_WORKERS
    args.prefetch_factor = PREFETCH_FACTOR
    args.total_steps = TOTAL_STEPS
    args.wanvace_save_dir = args.wanvace_save_dir or WANVACE_SAVE_DIR
    return args

def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    args = apply_global_config_to_args(args)

    if args.train_unet or args.train_wanvace:
        train_wanvace(args)
        return

    if not args.input_video:
        raise ValueError("--input_video is required when not using --train_unet preview mode")

    cudnn.enabled = True
    cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pass
    pass

    # 单 clip 测试/预览模式：也只加载一次模型。
    right_model = load_student_model(
        checkpoint_path=args.right_checkpoint,
        device=device,
        encoder=args.encoder,
        fp16=args.fp16,
        fp16_decoder_checkpoint=args.right_decoder_checkpoint,
    )
    left_model = load_student_model(
        checkpoint_path=args.left_checkpoint,
        device=device,
        encoder=args.encoder,
        fp16=args.fp16,
        fp16_decoder_checkpoint=args.left_decoder_checkpoint,
    )

    with torch.inference_mode():
        _ = prepare_r2l2r_one_clip(
            args,
            right_model=right_model,
            left_model=left_model,
            device=device,
        )


if __name__ == "__main__":
    main()