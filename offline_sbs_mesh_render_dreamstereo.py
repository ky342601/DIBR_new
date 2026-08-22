# infer_prepare.py

import os
# Reduce CUDA allocator fragmentation before torch initializes CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import gc
import cv2
import argparse
import time
import importlib
import importlib.util
import kornia
from typing import List, Tuple, Optional

import numpy as np
import torch
from torchvision.transforms import Compose

import subprocess
import tempfile
import imageio.v3 as iio

from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRasterizer,
    MeshRenderer,
    SoftPhongShader,
    TexturesUV,
    PointLights,
)
import torch.nn as nn
import torch.nn.functional as F
from utils import *

STUDENT_LAST_COL_Q = 0.10















from queue import Queue
from dataclasses import dataclass
import threading
import csv
from dataclasses import dataclass, field

STOP_TOKEN = object()

@dataclass
class PreprocessPacket:
    index: int
    frame_rgb: np.ndarray
    frame_pre: torch.Tensor
    fps: float

    decode_ms: float = 0.0
    preprocess_ms: float = 0.0
    pre_thread_total_ms: float = 0.0
    birth_ts_ms: float = 0.0

@dataclass
class DepthPacket:
    index: int
    frame_rgb: np.ndarray
    depth: np.ndarray
    fps: float

    decode_ms: float = 0.0
    preprocess_ms: float = 0.0
    pre_thread_total_ms: float = 0.0

    depth_wait_clip_ms: float = 0.0
    depth_infer_ms: float = 0.0
    depth_thread_total_ms: float = 0.0
    birth_ts_ms: float = 0.0

@dataclass
class RenderTimingRecord:
    index: int

    decode_ms: float
    preprocess_ms: float
    pre_thread_total_ms: float

    depth_wait_clip_ms: float
    depth_infer_ms: float
    depth_thread_total_ms: float

    depth_post_ms: float
    render_ms: float
    write_ms: float
    render_thread_total_ms: float

    end_to_end_ms: float

def sync_cuda_if_needed():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def now_ms():
    return time.perf_counter() * 1000.0


def release_cuda_cache(label: str = ""):
    """Release Python references and cached CUDA blocks before a memory-heavy stage."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    if label:
        print(f"[CUDA cache released] {label}")

def preprocess_worker(video_path, transform, preprocess_queue, max_frames=-1):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    idx = 0

    while True:
        if max_frames > 0 and idx >= max_frames:
            break

        t0 = now_ms()

        ok, frame_bgr = cap.read()

        t1 = now_ms()

        if not ok:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        t2 = now_ms()

        frame_pre = preprocess_one_frame(frame_rgb, transform)

        t3 = now_ms()

        packet = PreprocessPacket(
            index=idx,
            frame_rgb=frame_rgb,
            frame_pre=frame_pre,
            fps=fps,
            decode_ms=t1 - t0,
            preprocess_ms=t3 - t1,
            pre_thread_total_ms=t3 - t0,
            birth_ts_ms=t0,
        )

        preprocess_queue.put(packet)

        print(
            f"[Time][Preprocess] frame={idx:06d}, "
            f"decode={packet.decode_ms:.3f}ms, "
            f"preprocess={packet.preprocess_ms:.3f}ms, "
            f"total={packet.pre_thread_total_ms:.3f}ms"
        )

        idx += 1

    cap.release()
    preprocess_queue.put(STOP_TOKEN)

def depth_worker(
    model,
    preprocess_queue,
    depth_queue,
    device,
    clip_length=7,
    d_input_size=350,
):
    frame_buffer = []
    packet_buffer = []

    while True:
        item = preprocess_queue.get()

        if item is STOP_TOKEN:
            depth_queue.put(STOP_TOKEN)
            break

        t0 = now_ms()

        frame_buffer.append(item.frame_pre)
        packet_buffer.append(item)

        if len(frame_buffer) < clip_length:
            # clip 还没满，当前帧暂时无法输出深度
            continue

        if len(frame_buffer) > clip_length:
            frame_buffer.pop(0)
            packet_buffer.pop(0)

        t1 = now_ms()

        clip = torch.stack(frame_buffer, dim=0).unsqueeze(0).to(device, non_blocking=True)

        sync_cuda_if_needed()
        t2 = now_ms()

        with torch.no_grad():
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

        sync_cuda_if_needed()
        t3 = now_ms()

        # 取最后一帧作为当前实时输出
        pred = pred.squeeze(0)          # [T, 1, H, W] or [T, H, W]
        if pred.ndim == 4:
            depth = pred[-1].squeeze(0)
        else:
            depth = pred[-1]

        depth_np = depth.detach().cpu().float().numpy()

        t4 = now_ms()

        curr_packet = packet_buffer[-1]

        out_packet = DepthPacket(
            index=curr_packet.index,
            frame_rgb=curr_packet.frame_rgb,
            depth=depth_np,
            fps=curr_packet.fps,

            decode_ms=curr_packet.decode_ms,
            preprocess_ms=curr_packet.preprocess_ms,
            pre_thread_total_ms=curr_packet.pre_thread_total_ms,

            depth_wait_clip_ms=t1 - t0,
            depth_infer_ms=t3 - t2,
            depth_thread_total_ms=t4 - t0,
            birth_ts_ms=curr_packet.birth_ts_ms,
        )

        depth_queue.put(out_packet)

        print(
            f"[Time][Depth] frame={out_packet.index:06d}, "
            f"wait_clip={out_packet.depth_wait_clip_ms:.3f}ms, "
            f"infer={out_packet.depth_infer_ms:.3f}ms, "
            f"total={out_packet.depth_thread_total_ms:.3f}ms"
        )

def render_worker(
    depth_queue,
    output_path,
    device,
    fx,
    fy,
    cx,
    cy,
    baseline,
    near,
    far,
    crf=18,
    timing_csv_path=None,
):
    writer = None
    fps = None
    timing_records = []

    first_input_ts = None

    while True:
        item = depth_queue.get()

        if item is STOP_TOKEN:
            break

        if first_input_ts is None:
            first_input_ts = now_ms()

        frame_start = now_ms()

        frame_rgb = item.frame_rgb
        h, w = frame_rgb.shape[:2]

        if fps is None:
            fps = item.fps
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w * 2, h))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter: {output_path}")

        # 1. 深度后处理
        t0 = now_ms()

        z = convert_to_positive_depth(
            depth_pred=item.depth,
            near=near,
            far=far,
            percentile_screen=25.0,
        )

        t1 = now_ms()

        # 2. 右目渲染
        sync_cuda_if_needed()
        t2 = now_ms()

        right_rgb = render_right_view_pytorch3d(
            frame_rgb=frame_rgb,
            z_518=z,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            baseline=baseline,
            device=device,
        )

        sync_cuda_if_needed()
        t3 = now_ms()

        # 3. SBS 拼接 + 写入
        sbs_rgb = np.concatenate([frame_rgb, right_rgb], axis=1)
        sbs_bgr = cv2.cvtColor(sbs_rgb, cv2.COLOR_RGB2BGR)

        t4 = now_ms()

        writer.write(sbs_bgr)

        t5 = now_ms()

        record = RenderTimingRecord(
            index=item.index,

            decode_ms=item.decode_ms,
            preprocess_ms=item.preprocess_ms,
            pre_thread_total_ms=item.pre_thread_total_ms,

            depth_wait_clip_ms=item.depth_wait_clip_ms,
            depth_infer_ms=item.depth_infer_ms,
            depth_thread_total_ms=item.depth_thread_total_ms,

            depth_post_ms=t1 - t0,
            render_ms=t3 - t2,
            write_ms=t5 - t4,
            render_thread_total_ms=t5 - frame_start,

            end_to_end_ms=t5 - item.birth_ts_ms,
        )

        timing_records.append(record)

        print(
            f"[Time][Render] frame={record.index:06d}, "
            f"depth_post={record.depth_post_ms:.3f}ms, "
            f"render={record.render_ms:.3f}ms, "
            f"write={record.write_ms:.3f}ms, "
            f"render_total={record.render_thread_total_ms:.3f}ms, "
            f"pipeline_sum={record.end_to_end_ms:.3f}ms"
        )

    if writer is not None:
        writer.release()

    if timing_csv_path is not None and len(timing_records) > 0:
        save_timing_csv(timing_records, timing_csv_path)

    print("[Async render done]")

def save_timing_csv(records: List[RenderTimingRecord], csv_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)

    fieldnames = [
        "index",
        "decode_ms",
        "preprocess_ms",
        "pre_thread_total_ms",
        "depth_wait_clip_ms",
        "depth_infer_ms",
        "depth_thread_total_ms",
        "depth_post_ms",
        "render_ms",
        "write_ms",
        "render_thread_total_ms",
        "end_to_end_ms",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in records:
            writer.writerow({
                "index": r.index,
                "decode_ms": f"{r.decode_ms:.6f}",
                "preprocess_ms": f"{r.preprocess_ms:.6f}",
                "pre_thread_total_ms": f"{r.pre_thread_total_ms:.6f}",
                "depth_wait_clip_ms": f"{r.depth_wait_clip_ms:.6f}",
                "depth_infer_ms": f"{r.depth_infer_ms:.6f}",
                "depth_thread_total_ms": f"{r.depth_thread_total_ms:.6f}",
                "depth_post_ms": f"{r.depth_post_ms:.6f}",
                "render_ms": f"{r.render_ms:.6f}",
                "write_ms": f"{r.write_ms:.6f}",
                "render_thread_total_ms": f"{r.render_thread_total_ms:.6f}",
                "end_to_end_ms": f"{r.end_to_end_ms:.6f}",
            })

    print(f"[Timing CSV saved] {csv_path}")

    # 额外打印平均值
    def avg(name):
        return sum(getattr(r, name) for r in records) / max(len(records), 1)

    print("[Timing summary]")
    print(f"  frames: {len(records)}")
    print(f"  avg decode: {avg('decode_ms'):.3f} ms")
    print(f"  avg preprocess: {avg('preprocess_ms'):.3f} ms")
    print(f"  avg depth infer: {avg('depth_infer_ms'):.3f} ms")
    print(f"  avg depth post: {avg('depth_post_ms'):.3f} ms")
    print(f"  avg render: {avg('render_ms'):.3f} ms")
    print(f"  avg write: {avg('write_ms'):.3f} ms")
    print(f"  avg end-to-end: {avg('end_to_end_ms'):.3f} ms")

def run_async_pipeline(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = build_infer_transform(args.input_size)

    model = load_student_model(
        checkpoint_path=args.checkpoint,
        device=device,
        encoder=args.encoder,
    )

    preprocess_queue = Queue(maxsize=8)
    depth_queue = Queue(maxsize=8)

    t_pre = threading.Thread(
        target=preprocess_worker,
        args=(args.input_video, transform, preprocess_queue, args.max_frames),
        daemon=True,
    )

    t_depth = threading.Thread(
        target=depth_worker,
        args=(model, preprocess_queue, depth_queue, device, args.clip_length, args.d_input_size),
        daemon=True,
    )

    t_render = threading.Thread(
        target=render_worker,
        args=(
            depth_queue,
            args.save_sbs_video,
            device,
            args.fx,
            args.fy,
            args.cx,
            args.cy,
            args.baseline,
            args.near,
            args.far,
            args.sbs_crf,
            args.timing_csv,
        ),
        daemon=True,
    )

    t_pre.start()
    t_depth.start()
    t_render.start()

    t_pre.join()
    t_depth.join()
    t_render.join()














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


# ============================================================
# 1. 基础参数
# ============================================================

INPUT_SIZE = 518
D_INPUT_SIZE = 350
DEFAULT_CLIP_LENGTH = 7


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

def read_video_sequence(
    video_path: str,
    input_size: int = 518,
    max_frames: int = -1,
) -> Tuple[List[np.ndarray], torch.Tensor, float]:
    """
    读取一个完整视频，返回原始 RGB 帧和预处理后的网络输入帧。

    不使用训练 Dataset，因为训练 Dataset 会扫描目录、建立 clip 索引，
    并且写死过滤 1920x1080，不适合推理阶段。

    输入:
        video_path:
            输入视频路径

        input_size:
            网络输入尺寸，默认 518

        max_frames:
            最多读取多少帧，-1 表示读取完整视频

    返回:
        raw_frames_rgb:
            List[np.ndarray]
            每个元素是 [H_raw, W_raw, 3], RGB uint8
            用于后续 UV 贴图 / SBS 左目 / 原图分辨率输出

        preprocessed_frames:
            torch.Tensor
            [N, 3, 518, 518]
            用于输入 student 模型

        fps:
            原视频帧率
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    transform = build_infer_transform(input_size)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    raw_frames_rgb: List[np.ndarray] = []
    preprocessed_frames: List[torch.Tensor] = []

    frame_idx = 0

    total_read_ms = 0.0
    total_bgr2rgb_ms = 0.0
    total_preprocess_ms = 0.0
    total_loop_ms = 0.0

    while True:
        if max_frames > 0 and frame_idx >= max_frames:
            break

        t_loop0 = now_ms()

        # 1. 视频解码 / 读取
        t0 = now_ms()
        ok, frame_bgr = cap.read()
        t1 = now_ms()

        if not ok:
            break

        # 2. BGR -> RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        t2 = now_ms()

        # 3. 网络预处理：resize / normalize / PrepareForNet
        frame_pre = preprocess_one_frame(frame_rgb, transform)
        t3 = now_ms()

        # 4. 保存结果
        raw_frames_rgb.append(frame_rgb)
        preprocessed_frames.append(frame_pre)

        t_loop1 = now_ms()

        read_ms = t1 - t0
        bgr2rgb_ms = t2 - t1
        preprocess_ms = t3 - t2
        loop_ms = t_loop1 - t_loop0

        total_read_ms += read_ms
        total_bgr2rgb_ms += bgr2rgb_ms
        total_preprocess_ms += preprocess_ms
        total_loop_ms += loop_ms

        print(
            f"[Time][Preprocess] frame={frame_idx:06d}, "
            f"read={read_ms:.3f}ms, "
            f"bgr2rgb={bgr2rgb_ms:.3f}ms, "
            f"transform={preprocess_ms:.3f}ms, "
            f"total={loop_ms:.3f}ms"
        )

        frame_idx += 1

    cap.release()

    if len(preprocessed_frames) == 0:
        raise RuntimeError(f"No frames read from video: {video_path}")

    preprocessed_frames = torch.stack(preprocessed_frames, dim=0)

    print("[Video loaded]")
    print(f"  path: {video_path}")
    print(f"  frames: {len(raw_frames_rgb)}")
    print(f"  fps: {fps}")
    print(f"  raw frame shape: {raw_frames_rgb[0].shape}")
    print(f"  preprocessed shape: {preprocessed_frames.shape}")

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

    print("[Student model loaded]")
    print(f"  checkpoint: {checkpoint_path}")
    print(f"  encoder: {encoder}")
    print(f"  missing keys: {len(missing)}")
    print(f"  unexpected keys: {len(unexpected)}")
    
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

        print("[FP16 decoder loaded]")
        print(f"  fp16 decoder checkpoint: {fp16_decoder_checkpoint}")
        print(f"  loaded decoder keys: {len(loaded_keys)}")
        print(f"  skipped decoder keys: {len(skipped_keys)}")


    model = model.to(device)
    model.eval()

    return model


# ============================================================
# 5. 将视频帧整理成 clip，准备输入 student
# ============================================================

def make_clip_batches(
    preprocessed_frames: torch.Tensor,
    clip_length: int = 7,
    stride: int | None = None,
    device: torch.device | None = None,
):
    """
    推理阶段不再切分滑动窗口，而是将整个视频作为一个 clip 输入模型。

    输入:
        preprocessed_frames:
            [N, 3, 518, 518]

        clip_length:
            保留这个参数只是为了兼容原来的调用接口。
            当前函数不会用 clip_length 截断视频。

        stride:
            保留这个参数只是为了兼容原来的调用接口。
            当前函数不会使用 stride。

        device:
            是否提前把整个 clip 放到 GPU。

    返回:
        clips: List[(start_idx, valid_len, clip_tensor)]

        start_idx = 0
        valid_len = N
        clip_tensor = [1, N, 3, 518, 518]
    """
    assert preprocessed_frames.ndim == 4
    assert preprocessed_frames.shape[1] == 3

    num_frames = preprocessed_frames.shape[0]
    if num_frames == 0:
        return []

    # [N, 3, H, W] -> [1, N, 3, H, W]
    clip = preprocessed_frames.unsqueeze(0)

    if device is not None:
        clip = clip.to(device, non_blocking=True)

    clips = [(0, num_frames, clip)]

    print("[Clips prepared]")
    print(f"  num frames: {num_frames}")
    print("  mode: full video as one clip")
    print(f"  num clips: {len(clips)}")
    print(f"  one clip shape: {clip.shape}")

    return clips

def make_sliding_clip_batches(
    preprocessed_frames: torch.Tensor,
    clip_length: int = 7,
    stride: int | None = None,
    device: torch.device | None = None,
):
    """
    将 [N, 3, H, W] 的视频帧整理成滑动窗口 clips。

    返回:
        clips: List[(start_idx, valid_len, clip_tensor)]

    clip_tensor:
        [1, clip_length, 3, H, W]
    """
    assert preprocessed_frames.ndim == 4
    assert preprocessed_frames.shape[1] == 3

    num_frames = preprocessed_frames.shape[0]
    if num_frames == 0:
        return []

    if stride is None:
        # 默认 7 帧 clip，stride=3，约一半重叠
        stride = max(1, clip_length // 2)

    clips = []

    starts = list(range(0, num_frames, stride))

    # 保证最后一段覆盖到最后一帧
    last_start = max(0, num_frames - clip_length)
    if last_start not in starts:
        starts.append(last_start)

    starts = sorted(set([s for s in starts if s < num_frames]))

    for start in starts:
        end = min(start + clip_length, num_frames)

        clip = preprocessed_frames[start:end]
        valid_len = clip.shape[0]

        # 最后不足 clip_length，重复最后一帧补齐
        if valid_len < clip_length:
            pad_count = clip_length - valid_len
            pad = clip[-1:].repeat(pad_count, 1, 1, 1)
            clip = torch.cat([clip, pad], dim=0)

        clip = clip.unsqueeze(0)  # [1, T, 3, H, W]

        if device is not None:
            clip = clip.to(device, non_blocking=True)

        clips.append((start, valid_len, clip))

    print("[Sliding clips prepared]")
    print(f"  num frames: {num_frames}")
    print(f"  clip length: {clip_length}")
    print(f"  stride: {stride}")
    print(f"  num clips: {len(clips)}")
    print(f"  one clip shape: {clips[0][2].shape}")

    return clips

# ============================================================
# 6. 可选：准备推理函数骨架
# ============================================================

@torch.no_grad()
def infer_prepared_clips(
    model: torch.nn.Module,
    clips: List[Tuple[int, int, torch.Tensor]],
    num_frames: int,
    d_input_size: int = 350,
    fp16: bool = False,
) -> torch.Tensor:
    """
    对整段视频单 clip 推理。

    输入:
        clips:
            由 make_clip_batches 返回。
            当前应只有一个元素:
                start = 0
                valid_len = num_frames
                clip = [1, num_frames, 3, 518, 518]

        num_frames:
            原视频帧数。

    输出:
        all_depths:
            [num_frames, 518, 518]
    """
    assert len(clips) == 1, f"Expected one full-video clip, got {len(clips)}"

    start, valid_len, clip = clips[0]
    assert start == 0, f"Expected start=0, got {start}"
    assert valid_len == num_frames, f"valid_len={valid_len}, num_frames={num_frames}"

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    all_start = time.perf_counter()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_start = time.perf_counter()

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

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_end = time.perf_counter()

    infer_time = infer_end - infer_start

    if isinstance(pred, (tuple, list)):
        pred = pred[0]

    # 常见输出: [1, T, 1, 518, 518]
    assert pred.ndim == 5, f"Expected pred shape [1, T, 1, H, W], got {pred.shape}"

    B, T, C, H, W = pred.shape
    assert B == 1, f"Expected B=1, got {B}"
    assert C == 1, f"Expected C=1, got {C}"
    assert T >= valid_len, f"Model output T={T}, valid_len={valid_len}"

    # 只取有效帧
    pred = pred[:, :valid_len]        # [1, N, 1, H, W]

    # [1, N, 1, H, W] -> [N, H, W]
    pred_2d = pred.reshape(valid_len, H, W)

    # 推理时保持和训练时一致：逐帧标准化
    pred_2d = std_normalize(pred_2d)

    pred_2d = pred_2d.float()

    # 修正最后一列异常
    pred_2d = clamp_last_column_to_quantile(
        pred_2d,
        q=STUDENT_LAST_COL_Q,
    )

    # 输出到 CPU: [N, H, W]
    all_depths = pred_2d.detach().cpu().float()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    all_end = time.perf_counter()

    wall_time = all_end - all_start

    print("[Depth inference timing]")
    print("  mode: full video as one clip")
    print(f"  clips: 1")
    print(f"  output frames: {num_frames}")
    print(f"  clip shape: {clip.shape}")
    print(f"  pure model infer time: {infer_time:.4f}s")
    print(f"  wall time including postprocess/cpu copy: {wall_time:.4f}s")
    print(f"  model infer fps by output frames: {num_frames / max(infer_time, 1e-6):.2f} fps")
    print(f"  wall fps by output frames: {num_frames / max(wall_time, 1e-6):.2f} fps")

    return all_depths

@torch.no_grad()
def infer_prepared_clips_sliding(
    model: torch.nn.Module,
    clips,
    num_frames: int,
    d_input_size: int = 350,
    fp16: bool = False,
) -> torch.Tensor:
    """
    对滑动窗口 clips 做推理，并将重叠帧预测结果平均融合。

    输出:
        all_depths: [num_frames, H, W]
    """
    depth_sum = None
    depth_count = None

    for clip_idx, (start, valid_len, clip) in enumerate(clips):
        use_autocast = fp16 and clip.is_cuda

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_autocast,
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

        # 常见输出: [1, T, 1, H, W]
        pred = pred.squeeze(0)       # [T, 1, H, W]
        pred = pred[:valid_len]      # [valid_len, 1, H, W]
        pred = pred.squeeze(1)       # [valid_len, H, W]

        # fp16 推理后，后处理和融合统一转 fp32
        pred_cpu = pred.detach().cpu().float()

        if depth_sum is None:
            H, W = pred_cpu.shape[-2:]
            depth_sum = torch.zeros(num_frames, H, W, dtype=torch.float32)
            depth_count = torch.zeros(num_frames, 1, 1, dtype=torch.float32)

        end = start + valid_len

        depth_sum[start:end] += pred_cpu
        depth_count[start:end] += 1.0

        print(
            f"[Sliding infer] clip {clip_idx + 1}/{len(clips)}, "
            f"start={start}, valid_len={valid_len}, covered={start}:{end}"
        )

    depth_count = torch.clamp(depth_count, min=1.0)
    all_depths = depth_sum / depth_count

    print("[Sliding inference done]")
    print(f"  depths shape: {all_depths.shape}")
    print(f"  min count: {depth_count.min().item()}")
    print(f"  max count: {depth_count.max().item()}")

    return all_depths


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

@torch.no_grad()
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
        faces: [F, 3]
    """
    faces = []

    for y in range(height - 1):
        for x in range(width - 1):
            v00 = y * width + x
            v01 = y * width + (x + 1)
            v10 = (y + 1) * width + x
            v11 = (y + 1) * width + (x + 1)

            # 两个三角形
            faces.append([v00, v10, v01])
            faces.append([v01, v10, v11])

    return torch.tensor(faces, dtype=torch.int64, device=device)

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
    blur_radius: float = 0.0,
    faces_per_pixel: int = 1,
    enable_depth_face_cut: bool = True,
    depth_edge_ratio: float = 0.12,
    depth_edge_abs: float | None = None,
    enable_hole_inpaint: bool = True,
    inpaint_radius: int = 3,
    extra_mask_texture: Optional[np.ndarray] = None,
    return_extra_mask: bool = False,
):
    """
    用 PyTorch3D 将左目 RGB + 深度 mesh 渲染成右目图像。

    输入:
        frame_rgb:
            原图 RGB，[H_raw, W_raw, 3]，任意分辨率

        z_518:
            正深度，[518, 518]

        fx, fy, cx, cy:
            原图分辨率下的相机内参

        baseline:
            左右眼基线，单位和 z_518 一致。
            如果 z 是相对深度，baseline 也是相对尺度。

    输出:
        right_rgb:
            [H_raw, W_raw, 3], uint8, RGB
    """
    t_all0 = now_ms()

    raw_h, raw_w = frame_rgb.shape[:2]
    depth_h, depth_w = z_518.shape[:2]

    # 1. 内参缩放
    t0 = now_ms()

    fx_d, fy_d, cx_d, cy_d = scale_intrinsics_to_depth_grid(
        fx, fy, cx, cy,
        src_width=raw_w,
        src_height=raw_h,
        depth_width=depth_w,
        depth_height=depth_h,
    )

    t1 = now_ms()

    # 2. 反投影 vertices
    verts = depth_to_mesh_vertices(
        z=z_518,
        fx_d=fx_d,
        fy_d=fy_d,
        cx_d=cx_d,
        cy_d=cy_d,
        device=device,
    )

    sync_cuda_if_needed()
    t2 = now_ms()

    # 3. faces / uvs
    if enable_depth_face_cut:
        # 深度断边后，每一帧 faces 都可能不同，不能复用 faces_cache
        faces = build_grid_faces_with_depth_cut(
            z=z_518,
            device=device,
            depth_edge_ratio=depth_edge_ratio,
            depth_edge_abs=depth_edge_abs,
        )
    else:
        if faces_cache is None:
            faces = build_grid_faces(depth_h, depth_w, device)
        else:
            faces = faces_cache

    if uvs_cache is None:
        verts_uvs = build_grid_uvs(depth_h, depth_w, device, flip_v=True)
    else:
        verts_uvs = uvs_cache

    if enable_depth_face_cut:
        # faces 被按深度动态裁剪后，UV faces 必须和 faces 同步
        faces_uvs = faces.clone()
    else:
        if faces_uvs_cache is None:
            faces_uvs = faces.clone()
        else:
            faces_uvs = faces_uvs_cache

    sync_cuda_if_needed()
    t3 = now_ms()

    # 4. texture / mesh
    texture_maps = make_texture_from_rgb(frame_rgb, device)

    textures = TexturesUV(
        maps=texture_maps,
        faces_uvs=[faces_uvs],
        verts_uvs=[verts_uvs],
    )

    mesh = Meshes(
        verts=[verts],
        faces=[faces],
        textures=textures,
    )

    sync_cuda_if_needed()
    t4 = now_ms()

    # 5. camera / raster / renderer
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

    sync_cuda_if_needed()
    t5 = now_ms()

    # 6. PyTorch3D 真正渲染
    sync_cuda_if_needed()
    t_render0 = now_ms()

    with torch.no_grad():
        rendered = renderer(mesh)

        # 额外：把 source-space 的 gradient_left_mask 作为纹理，渲染到右目视角
    extra_mask_right_np = None

    if extra_mask_texture is not None:
        mask_tex = extra_mask_texture.astype(np.float32)

        # 支持 [H,W] 或 [H,W,1] 或 [H,W,3]
        if mask_tex.ndim == 2:
            mask_tex = mask_tex[..., None]
        if mask_tex.shape[-1] == 1:
            mask_tex = np.repeat(mask_tex, 3, axis=-1)

        # 如果是 0~255，归一化到 0~1
        if mask_tex.max() > 1.5:
            mask_tex = mask_tex / 255.0

        mask_tex = np.clip(mask_tex, 0.0, 1.0)

        mask_maps = torch.from_numpy(mask_tex).float().to(device).unsqueeze(0)

        mask_textures = TexturesUV(
            maps=mask_maps,
            faces_uvs=[faces_uvs],
            verts_uvs=[verts_uvs],
        )

        mask_mesh = Meshes(
            verts=[verts],
            faces=[faces],
            textures=mask_textures,
        )

        with torch.no_grad():
            rendered_mask = renderer(mask_mesh)

        # rendered_mask: [1,H,W,4]
        mask_val = rendered_mask[0, ..., 0]
        mask_alpha = rendered_mask[0, ..., 3]

        # mask_val > 0.5 表示 gradient_left_mask 投影到了这个右目位置
        extra_mask_right = ((mask_val > 0.5) & (mask_alpha > 0.5)).float()
        extra_mask_right_np = (
            extra_mask_right.detach().cpu().numpy().astype(np.uint8) * 255
        )

    sync_cuda_if_needed()
    t_render1 = now_ms()

    # 7. GPU -> CPU

    rgba = rendered[0]
    right = rgba[..., :3]
    alpha = rgba[..., 3]

    t_copy0 = now_ms()
    right_np = right.detach().cpu().numpy()
    t_copy1 = now_ms()
    right_np = np.clip(right_np * 255.0, 0, 255).astype(np.uint8)
    t_all1 = now_ms()

    if enable_hole_inpaint:
        hole_mask = (alpha.detach().cpu().numpy() < 0.5).astype(np.uint8) * 255

        if hole_mask.any():
            # 稍微膨胀一下，覆盖洞边缘黑边
            kernel = np.ones((3, 3), np.uint8)
            hole_mask = cv2.dilate(hole_mask, kernel, iterations=1)

            right_np = cv2.inpaint(
                right_np,
                hole_mask,
                inpaint_radius,
                cv2.INPAINT_TELEA,
            )


    
    print(
        f"[Time][RenderDetail] "
        f"intrinsics={t1 - t0:.3f}ms, "
        f"vertices={t2 - t1:.3f}ms, "
        f"faces_uvs={t3 - t2:.3f}ms, "
        f"mesh_texture={t4 - t3:.3f}ms, "
        f"renderer_create={t5 - t4:.3f}ms, "
        f"pytorch3d_render={t_render1 - t_render0:.3f}ms, "
        f"gpu_to_cpu={t_copy1 - t_copy0:.3f}ms, "
        f"total={t_all1 - t_all0:.3f}ms"
    )

    if return_extra_mask:
        if extra_mask_right_np is None:
            extra_mask_right_np = np.zeros(right_np.shape[:2], dtype=np.uint8)
        return right_np, extra_mask_right_np

    return right_np


# ============================================================
# 12. SBS 拼接和 ffmpeg 高质量导出
# ============================================================

def write_sbs_video_ffmpeg(
    left_frames_rgb: List[np.ndarray],
    right_frames_rgb: List[np.ndarray],
    output_path: str,
    fps: float,
    crf: int = 18,
    preset: str = "slow",
):
    """
    将左右目 RGB 帧拼成 SBS 视频，并用 ffmpeg 导出 H.264 mp4。

    输出:
        [left | right] 横向拼接视频

    crf:
        越小画质越高，文件越大。
        18 通常接近 visually lossless。
        可选 16~20。
    """
    assert len(left_frames_rgb) == len(right_frames_rgb)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, (left, right) in enumerate(zip(left_frames_rgb, right_frames_rgb)):
            if right.shape[:2] != left.shape[:2]:
                right = cv2.resize(
                    right,
                    (left.shape[1], left.shape[0]),
                    interpolation=cv2.INTER_CUBIC,
                )

            sbs = np.concatenate([left, right], axis=1)
            frame_path = os.path.join(tmpdir, f"frame_{i:06d}.png")

            # imageio 写 RGB，不用转 BGR
            iio.imwrite(frame_path, sbs)

        cmd = [
            "ffmpeg",
            "-y",
            "-framerate", str(fps),
            "-i", os.path.join(tmpdir, "frame_%06d.png"),
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ]

        print("[FFmpeg]", " ".join(cmd))
        subprocess.run(cmd, check=True)

    print("[SBS video saved]")
    print(f"  path: {output_path}")
    print(f"  fps: {fps}")
    print(f"  frames: {len(left_frames_rgb)}")


def write_rgb_video_ffmpeg(
    frames_rgb: List[np.ndarray],
    output_path: str,
    fps: float,
    crf: int = 18,
    preset: str = "slow",
):
    """
    保存普通 RGB 视频。
    frames_rgb: List[[H,W,3] uint8 RGB]
    """
    if not output_path:
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, frame in enumerate(frames_rgb):
            frame_path = os.path.join(tmpdir, f"frame_{i:06d}.png")
            iio.imwrite(frame_path, frame)

        cmd = [
            "ffmpeg",
            "-y",
            "-framerate", str(fps),
            "-i", os.path.join(tmpdir, "frame_%06d.png"),
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ]

        print("[FFmpeg RGB]", " ".join(cmd))
        subprocess.run(cmd, check=True)

    print(f"[RGB video saved] {output_path}")


def write_gray_mask_video_ffmpeg(
    frames_gray: List[np.ndarray],
    output_path: str,
    fps: float,
    preset: str = "slow",
):
    """
    保存灰度 mask 视频。
    frames_gray: List[[H,W] uint8], 0/255
    """
    if not output_path:
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, mask in enumerate(frames_gray):
            mask = mask.astype(np.uint8)
            frame_path = os.path.join(tmpdir, f"frame_{i:06d}.png")
            iio.imwrite(frame_path, mask)

        # 用 crf 0 尽量无损，避免 mask 被压缩污染。
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate", str(fps),
            "-i", os.path.join(tmpdir, "frame_%06d.png"),
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", "0",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ]

        print("[FFmpeg MASK]", " ".join(cmd))
        subprocess.run(cmd, check=True)

    print(f"[Mask video saved] {output_path}")




# ============================================================
# 13.5 可选：训练好的 DreamStereo (WanVace) 增强右目渲染结果
# ============================================================
#
# 这里把原来的 MaskedResidualUNet 残差增强整体替换为 DreamStereo / WanVace
# (dense one-step LoRA) 增强。与 r2l2r_train_dreamstereo.py 的训练逻辑保持一致：
#
#   训练阶段 (train_wanvace):
#       input_frames  = [R_roundtrip 1024x576]，range [-1,1]
#       input_masks   = [target_mask 1024x576]，range [0,1]
#       target_frames = [R_gt 1024x576]
#       loss = trainer.training_step(...)["loss"]
#
#   推理阶段 (本文件):
#       用同样的 WanVaceDenseOneStepTrainer 构造模型，加载训练好的 LoRA 权重，
#       将 mesh 渲染出来的右目 (r_roundtrip) 与 target_mask resize 到 1024x576，
#       调用 trainer 的生成接口得到修复后的右目，再 resize 回原分辨率，
#       只在 target_mask 区域内混合回原始高分辨率右目，保留 mask 外的高频纹理。


WANVACE_TRAIN_HEIGHT = 576
WANVACE_TRAIN_WIDTH = 1024


@torch.no_grad()
def build_context_masks_torch(target_masks: torch.Tensor, dilate_kernel: int = 41) -> torch.Tensor:
    """
    target_masks: [T,1,H,W] 0/1
    return:       [T,1,H,W] 0/1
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
    return context


def _u8_frames_to_tensor(frames: List[np.ndarray]) -> torch.Tensor:
    """List[[H,W,3] uint8 RGB] -> [T,3,H,W] float32, 0~1。"""
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def _mask_frames_to_tensor(masks: List[np.ndarray]) -> torch.Tensor:
    """List[[H,W] uint8/float mask] -> [T,1,H,W] float32, 0/1。"""
    arr = np.stack([(m > 0).astype(np.float32) for m in masks], axis=0)
    return torch.from_numpy(arr[:, None]).contiguous()


def _tensor_to_u8_frames(x: torch.Tensor, out_hw: Optional[Tuple[int, int]] = None) -> List[np.ndarray]:
    """[T,3,H,W] 0~1 -> List[[H,W,3] uint8 RGB]。"""
    x = x.detach().cpu().float().clamp(0.0, 1.0)
    if out_hw is not None and tuple(x.shape[-2:]) != tuple(out_hw):
        x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
    arr = (x.permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return [arr[i].copy() for i in range(arr.shape[0])]


def resize_clip_for_wanvace(
    rgb_01: torch.Tensor,
    mask_01: Optional[torch.Tensor] = None,
    size_hw: Tuple[int, int] = (WANVACE_TRAIN_HEIGHT, WANVACE_TRAIN_WIDTH),
):
    """
    与 r2l2r_train_dreamstereo.py 的 resize_clip_for_wanvace 保持一致：

        video: [3,T,576,1024], range [-1,1]
        mask:  [1,T,576,1024], range [0,1]

    RGB 用 bilinear，mask 用 nearest。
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
    从 wan.vace 调取 WanVaceDenseOneStepTrainer。
    与 r2l2r_train_dreamstereo.py 中的同名函数保持一致。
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
    加载 WanVace 配置对象，与训练脚本保持一致。

    支持：
      1. --wanvace_config_path /path/to/config.py
      2. --wanvace_config_module package.config (+ --wanvace_config_name)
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
                "WanVace inference requires --wanvace_config_module or --wanvace_config_path"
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


def load_wanvace_checkpoint(trainer, resume_path: str, device: torch.device) -> int:
    """
    加载 save_wanvace_checkpoint() 保存的训练好的 LoRA (+ 可选 VACE 条件层) 权重。

    与 r2l2r_train_dreamstereo.py 的 load_wanvace_checkpoint_if_needed 对齐，
    只用于推理：只恢复 trainable 权重，不恢复 optimizer。

    返回 ckpt 中保存的 step（没有则为 0）。
    """
    if not resume_path:
        raise ValueError("WanVace checkpoint path is empty")
    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"WanVace checkpoint not found: {resume_path}")

    ckpt = torch.load(resume_path, map_location="cpu")
    if hasattr(trainer, "load_trainable_checkpoint"):
        trainer.load_trainable_checkpoint(resume_path, strict=False)
    elif isinstance(ckpt, dict) and "trainable" in ckpt:
        trainer.load_trainable_state_dict(ckpt["trainable"], strict=False)
    else:
        trainer.load_trainable_state_dict(ckpt, strict=False)

    step = int(ckpt.get("step", 0) or 0) if isinstance(ckpt, dict) else 0
    print("[WanVace LoRA loaded]")
    print(f"  checkpoint: {resume_path}")
    print(f"  step: {step}")
    return step


def install_dit_vae_gpu_offload(trainer, device: torch.device):
    """
    推理省显存模式：让 WanVace 的 DiT/VACE 主体和 VAE 尽量不要同时常驻 GPU。

    典型推理顺序是：
        VAE encode 条件视频/mask -> DiT 预测 x0 latent -> VAE decode x0 latent

    默认实现里 DiT 和 VAE 会同时留在 GPU 上，VAE decode 时峰值显存很高。
    这里通过 monkey patch 两个入口：
        1) encode_vace_context：只在 VAE encode 期间把 VAE 放到 GPU，encode 后立刻挪回 CPU；
           然后把 DiT/VACE 主体放回 GPU，准备后续 forward。
        2) decode_latent：decode 前把 DiT/VACE 主体挪到 CPU 并清缓存，再把 VAE 放到 GPU decode；
           decode 完后 VAE 再挪回 CPU。下一窗口开始时 encode_vace_context 会再把 DiT 放回 GPU。

    这会显著牺牲速度，但能降低单卡峰值显存。
    """
    if getattr(trainer, "_dit_vae_gpu_offload_installed", False):
        return trainer

    cpu_device = torch.device("cpu")
    target_device = torch.device(device)

    def _move_vae(to_device: torch.device):
        vae = getattr(trainer, "vae", None)
        if vae is None:
            return
        if hasattr(vae, "model") and hasattr(vae.model, "to"):
            vae.model.to(to_device)
        elif hasattr(vae, "to"):
            vae.to(to_device)
        # WanVAE 实现里可能保存了 device 字段；同步更新，避免 encode/decode 内部按旧 device 放张量。
        if hasattr(vae, "device"):
            vae.device = to_device

    def _move_model(to_device: torch.device):
        model = getattr(trainer, "model", None)
        if model is not None and hasattr(model, "to"):
            model.to(to_device)

    orig_encode_vace_context = trainer.encode_vace_context if hasattr(trainer, "encode_vace_context") else None
    orig_decode_latent = trainer.decode_latent if hasattr(trainer, "decode_latent") else None

    if orig_encode_vace_context is None or orig_decode_latent is None:
        print("[WanVace offload] skip: trainer has no encode_vace_context/decode_latent")
        return trainer

    def encode_vace_context_offload(input_frames, input_masks, input_ref_images=None):
        # VAE encode 阶段：VAE 上 GPU，DiT 不必占 GPU。
        _move_model(cpu_device)
        release_cuda_cache("WanVace offload: DiT moved to CPU before VAE encode")
        _move_vae(target_device)
        out = orig_encode_vace_context(input_frames, input_masks, input_ref_images=input_ref_images)
        # encode 的 latent 已经在 GPU；VAE 权重可以撤下去，给 DiT forward 腾显存。
        _move_vae(cpu_device)
        release_cuda_cache("WanVace offload: VAE moved to CPU after encode")
        _move_model(target_device)
        release_cuda_cache("WanVace offload: DiT moved to GPU for forward")
        return out

    def decode_latent_offload(zs, ref_images=None, vae=None, input_ref_images=None):
        # VAE decode 阶段：DiT 已经完成 x0 latent 预测，先撤到 CPU，再把 VAE 放回 GPU。
        _move_model(cpu_device)
        release_cuda_cache("WanVace offload: DiT moved to CPU before VAE decode")
        _move_vae(target_device)
        # 兼容当前 wan/vace.py 里 decode_latent 可能用 ref_images 或 input_ref_images 两种名字。
        try:
            out = orig_decode_latent(
                zs,
                ref_images=ref_images,
                vae=vae,
                input_ref_images=input_ref_images,
            )
        except TypeError as e:
            if "input_ref_images" not in str(e):
                raise
            if ref_images is None and input_ref_images is not None:
                ref_images_use = input_ref_images
            else:
                ref_images_use = ref_images
            out = orig_decode_latent(zs, ref_images=ref_images_use, vae=vae)
        _move_vae(cpu_device)
        release_cuda_cache("WanVace offload: VAE moved to CPU after decode")
        return out

    trainer.encode_vace_context = encode_vace_context_offload
    trainer.decode_latent = decode_latent_offload
    trainer._dit_vae_gpu_offload_installed = True

    # 初始化后先把 VAE 挪到 CPU；真正需要 encode/decode 时再搬回 GPU。
    _move_vae(cpu_device)
    release_cuda_cache("WanVace offload installed: VAE moved to CPU")
    print("[WanVace offload] enabled: DiT and VAE will not stay on GPU at the same time")
    return trainer


def load_dreamstereo_for_inference(
    args,
    device: torch.device,
):
    """
    构造 WanVaceDenseOneStepTrainer（沿用训练脚本的构造方式），
    加载训练好的 LoRA 权重，返回一个可用于推理的 trainer。

    需要 args 提供与训练脚本一致的 wanvace_* 字段（见 build_arg_parser）。
    """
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

    trainer.model.to(device)

    # 加载训练好的 LoRA 权重
    load_wanvace_checkpoint(trainer, resume_path=args.wanvace_checkpoint, device=device)

    # 推理模式：冻结全部参数，关闭梯度
    trainer.model.eval()
    for p in trainer.model.parameters():
        p.requires_grad_(False)

    # 省显存：推理时让 DiT/VACE 主体与 VAE 不同时常驻 GPU。
    # 会明显变慢，但可降低 VAE decode 阶段的峰值显存。
    install_dit_vae_gpu_offload(trainer, device)

    print("[DreamStereo (WanVace) loaded for inference]")
    print(f"  module: {args.wanvace_module}")
    print(f"  checkpoint_dir: {args.wanvace_checkpoint_dir}")
    print(f"  lora_rank: {args.wanvace_lora_rank}, lora_alpha: {args.wanvace_lora_alpha}")

    return trainer


def _wanvace_generate_clip(
    trainer,
    cond_video: torch.Tensor,   # [3,T,H,W], range [-1,1]
    repair_mask: torch.Tensor,  # [1,T,H,W], range [0,1]
    context_scale: float = 1.0,
):
    """
    调用 WanVace 的推理接口，得到修复后的右目 clip。

    注意：这里是 offline inference/enhancement，不能 fallback 到 training_step。
    training_step 需要 target_frames；推理阶段没有 GT target，传 None 会导致
    encode_target_latent(target_frames) 中 len(None) 报错。

    优先级：
        1. trainer.enhance_clip(cond_video=..., repair_mask=..., ...)
        2. trainer.inference_step(input_frames=[...], input_masks=[...], ...)
        3. trainer.generate / trainer.sample（兼容其他实现）

    统一返回 [3,T,H,W]、range [-1,1] 的视频张量。
    """
    input_frames = [cond_video]
    input_masks = [repair_mask]

    # 1) 最推荐：WanVaceDenseOneStepTrainer 的单 clip 推理封装。
    if hasattr(trainer, "enhance_clip"):
        out = trainer.enhance_clip(
            cond_video=cond_video,
            repair_mask=repair_mask,
            context_scale=context_scale,
        )
    # 2) 标准高层推理接口。
    elif hasattr(trainer, "inference_step"):
        out = trainer.inference_step(
            input_frames=input_frames,
            input_masks=input_masks,
            input_ref_images=None,
            context_scale=context_scale,
        )
    # 3) 兼容其他可能的推理接口；如果内部报错，直接暴露真实错误。
    elif hasattr(trainer, "generate"):
        out = trainer.generate(
            input_frames=input_frames,
            input_masks=input_masks,
            input_ref_images=None,
            context_scale=context_scale,
        )
    elif hasattr(trainer, "sample"):
        out = trainer.sample(
            input_frames=input_frames,
            input_masks=input_masks,
            input_ref_images=None,
            context_scale=context_scale,
        )
    else:
        raise RuntimeError(
            "WanVace trainer exposes no inference interface. "
            "Expected enhance_clip(), inference_step(), generate(), or sample(). "
            "Do not use training_step() for offline inference."
        )

    # 统一解析输出：尽量从常见 key / 类型里取出解码后的视频张量。
    video = None
    if torch.is_tensor(out):
        video = out
    elif isinstance(out, (list, tuple)) and len(out) > 0:
        video = out[0]
    elif isinstance(out, dict):
        for key in ("video", "videos", "output", "outputs", "decoded", "samples", "pred", "frames", "video_pred"):
            if key in out and out[key] is not None:
                video = out[key]
                break
        if video is None:
            raise RuntimeError(
                f"Cannot find decoded video in WanVace output dict keys={list(out.keys())}"
            )

    if isinstance(video, (list, tuple)) and len(video) > 0:
        video = video[0]
    if not torch.is_tensor(video):
        raise RuntimeError(f"WanVace output video is not a tensor: type={type(video)}")

    # 期望 [3,T,H,W]；兼容 [1,3,T,H,W] / [T,3,H,W]。
    if video.ndim == 5:
        video = video[0]
    if video.ndim != 4:
        raise RuntimeError(f"Expected WanVace video [3,T,H,W], got {tuple(video.shape)}")
    if video.shape[0] != 3 and video.shape[1] == 3:
        # [T,3,H,W] -> [3,T,H,W]
        video = video.permute(1, 0, 2, 3).contiguous()
    if video.shape[0] != 3:
        raise RuntimeError(f"Expected WanVace video channel-first [3,T,H,W], got {tuple(video.shape)}")

    return video


@torch.no_grad()
def enhance_right_frames_with_dreamstereo(
    right_frames_rgb: List[np.ndarray],
    target_masks: List[np.ndarray],
    trainer,
    device: torch.device,
    wanvace_height: int = WANVACE_TRAIN_HEIGHT,
    wanvace_width: int = WANVACE_TRAIN_WIDTH,
    num_frames: int = 9,
    overlap_frames: int = 3,
    context_scale: float = 1.0,
    feather_mask: bool = True,
    feather_kernel: int = 15,
    amp: bool = True,
) -> List[np.ndarray]:
    """
    用 DreamStereo (WanVace) 对 mesh 渲染完成后的右目图像做修复 / 增强。

    与训练 (train_wanvace) 的数据接口保持一致：
        cond_video  = resize(r_roundtrip) -> [3,T,576,1024], [-1,1]
        repair_mask = resize(target_mask) -> [1,T,576,1024], [0,1]
        enhanced    = WanVace.generate(input_frames=[cond_video], input_masks=[repair_mask])

    WanVace 一次处理 num_frames（默认 9）帧；推理阶段采用滑窗，
    默认 overlap_frames=3，因此窗口步长为 num_frames-overlap_frames。
    每个窗口生成后 resize 回原分辨率，只在 target_mask 区域内混合回原始右目；
    重叠帧用线性权重融合，减少窗口边界跳变，mask 外保留原始 DIBR 右目的高频细节。

    输入：
      right_frames_rgb: mesh/inpaint 后右目，[H,W,3] uint8 RGB
      target_masks:     投影到右目视角的修复区 mask，[H,W] 0/255

    输出：
      enhanced_right_frames: 与原 right_frames_rgb 同分辨率的增强右目图像。
    """
    if len(right_frames_rgb) == 0:
        return right_frames_rgb
    if len(right_frames_rgb) != len(target_masks):
        raise ValueError(
            f"right_frames and target_masks length mismatch: "
            f"{len(right_frames_rgb)} vs {len(target_masks)}"
        )

    raw_h, raw_w = right_frames_rgb[0].shape[:2]

    # 原分辨率右目与原分辨率 mask，用于最后在 mask 内混合，保留高频细节。
    right_raw = _u8_frames_to_tensor(right_frames_rgb)      # [T,3,H,W], 0~1, CPU
    mask_raw = _mask_frames_to_tensor(target_masks)         # [T,1,H,W], 0/1, CPU

    total_frames = right_raw.shape[0]
    chunk = max(1, int(num_frames))
    overlap = max(0, int(overlap_frames))
    if chunk <= 1:
        overlap = 0
    else:
        overlap = min(overlap, chunk - 1)
    stride = max(1, chunk - overlap)
    size_hw = (int(wanvace_height), int(wanvace_width))

    # 滑窗起点：默认 9 帧窗口、3 帧重叠，即 stride=6。
    # 最后一个窗口强制覆盖到最后一帧；如果不能整除，尾部实际重叠可能大于 overlap。
    if total_frames <= chunk:
        starts = [0]
    else:
        starts = list(range(0, max(total_frames - chunk + 1, 1), stride))
        last_start = max(0, total_frames - chunk)
        if last_start not in starts:
            starts.append(last_start)
        starts = sorted(set(starts))

    enhanced_sum = torch.zeros_like(right_raw, dtype=torch.float32)      # [T,3,H,W], CPU
    enhanced_weight = torch.zeros(total_frames, 1, raw_h, raw_w, dtype=torch.float32)  # [T,1,H,W], CPU

    print("[DreamStereo (WanVace) enhancement]")
    print(f"  mode: sliding-window generation")
    print(f"  frames: {total_frames}")
    print(f"  wanvace_size: {wanvace_width}x{wanvace_height}")
    print(f"  num_frames per window: {chunk}")
    print(f"  overlap_frames: {overlap}")
    print(f"  stride: {stride}")
    print(f"  windows: {len(starts)}")
    print(f"  context_scale: {context_scale}")

    for win_idx, start in enumerate(starts):
        end = min(start + chunk, total_frames)
        cur_len = end - start

        right_chunk = right_raw[start:end].to(device, non_blocking=True).float()   # [t,3,H,W] 0~1
        mask_chunk = (mask_raw[start:end].to(device, non_blocking=True).float() > 0.5).float()  # [t,1,H,W]

        # WanVace 需要固定 num_frames；不足时重复最后一帧补齐，生成后再裁回 cur_len。
        if cur_len < chunk:
            pad_n = chunk - cur_len
            right_chunk = torch.cat([right_chunk, right_chunk[-1:].repeat(pad_n, 1, 1, 1)], dim=0)
            mask_chunk = torch.cat([mask_chunk, mask_chunk[-1:].repeat(pad_n, 1, 1, 1)], dim=0)

        # resize 到 WanVace 训练尺度并转成训练接口格式。
        cond_video, repair_mask = resize_clip_for_wanvace(
            right_chunk,
            mask_chunk,
            size_hw=size_hw,
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=(amp and device.type == "cuda"),
        ):
            gen_video = _wanvace_generate_clip(
                trainer,
                cond_video=cond_video,
                repair_mask=repair_mask,
                context_scale=context_scale,
            )  # [3,T,576,1024], range [-1,1]

        # [-1,1] -> 0~1, [3,T,h,w] -> [T,3,h,w]
        gen_video = gen_video.float().add(1.0).mul(0.5).clamp(0.0, 1.0)
        gen_video = gen_video.permute(1, 0, 2, 3).contiguous()  # [T,3,h,w]

        # 裁回当前窗口的有效帧
        gen_video = gen_video[:cur_len]

        # resize 回原分辨率
        gen_raw = F.interpolate(
            gen_video,
            size=(raw_h, raw_w),
            mode="bilinear",
            align_corners=False,
        )  # [t,3,H,W], 0~1

        mask_raw_slice = mask_raw[start:end]  # CPU [t,1,H,W]

        # 可选：对原分辨率 mask 做轻微 feather，减少硬边界。
        if feather_mask and feather_kernel is not None and feather_kernel > 1:
            k = int(feather_kernel)
            if k % 2 == 0:
                k += 1
            mask_np = mask_raw_slice.numpy()
            feathered = []
            for i in range(mask_np.shape[0]):
                m = mask_np[i, 0].astype(np.float32)
                m = cv2.GaussianBlur(m, (k, k), 0)
                m = np.clip(m, 0.0, 1.0)
                feathered.append(m[None])
            mask_weight = torch.from_numpy(np.stack(feathered, axis=0)).to(device=device, dtype=torch.float32)
        else:
            mask_weight = (mask_raw_slice.to(device, non_blocking=True).float() > 0.5).float()

        # 只在 target_mask 区域内用 WanVace 生成结果替换原始右目，mask 外保留原始高频纹理。
        right_raw_dev = right_raw[start:end].to(device, non_blocking=True).float()
        enhanced_chunk = torch.clamp(
            right_raw_dev * (1.0 - mask_weight) + gen_raw * mask_weight,
            0.0,
            1.0,
        )

        # 滑窗融合权重：
        #   与前一窗口重叠的部分从 0 -> 1 淡入；
        #   与后一窗口重叠的部分从 1 -> 0 淡出。
        # 这样重叠帧不会硬切换，尾部强制覆盖导致的额外重叠也会被平滑处理。
        frame_weight = torch.ones(cur_len, dtype=torch.float32, device=device)
        if win_idx > 0:
            prev_end = min(starts[win_idx - 1] + chunk, total_frames)
            fade_in = max(0, prev_end - start)
            if fade_in > 0:
                fade_in = min(fade_in, cur_len)
                frame_weight[:fade_in] = torch.linspace(
                    0.0, 1.0, fade_in + 2, device=device, dtype=torch.float32
                )[1:-1]
        if win_idx + 1 < len(starts):
            next_start = starts[win_idx + 1]
            fade_out = max(0, end - next_start)
            if fade_out > 0:
                fade_out = min(fade_out, cur_len)
                out_w = torch.linspace(
                    1.0, 0.0, fade_out + 2, device=device, dtype=torch.float32
                )[1:-1]
                frame_weight[-fade_out:] = torch.minimum(frame_weight[-fade_out:], out_w)

        weight_4d = frame_weight.view(cur_len, 1, 1, 1)
        enhanced_sum[start:end] += (enhanced_chunk * weight_4d).detach().cpu()
        enhanced_weight[start:end] += weight_4d.detach().cpu()

        del right_chunk, mask_chunk, cond_video, repair_mask
        del gen_video, gen_raw, mask_weight, right_raw_dev, enhanced_chunk, frame_weight, weight_4d
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"[DreamStereo window] {win_idx + 1}/{len(starts)}, frames={start}:{end} / {total_frames}")

    enhanced_weight = torch.clamp(enhanced_weight, min=1e-6)
    enhanced_raw = enhanced_sum / enhanced_weight
    enhanced_frames = _tensor_to_u8_frames(enhanced_raw, out_hw=None)
    print("[DreamStereo (WanVace) enhancement done]")
    print(f"  frames: {len(enhanced_frames)}")
    print(f"  raw size: {raw_w}x{raw_h}")
    print(f"  feather mask: {feather_mask}, kernel={feather_kernel}")
    return enhanced_frames


# ============================================================
# 13. 从深度序列渲染右目并导出 SBS
# ============================================================

def render_sbs_from_depths(
    raw_frames_rgb: List[np.ndarray],
    depths: torch.Tensor,
    fps: float,
    output_sbs_path: str,
    device: torch.device,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    baseline: float = 0.06,
    near: float = 1.0,
    far: float = 20.0,
    crf: int = 18,
    enable_depth_face_cut: bool = True,
    depth_edge_ratio: float = 0.12,
    depth_edge_abs: float | None = None,
    enable_hole_inpaint: bool = True,
    inpaint_radius: int = 3,
    output_reprojected_path: str = "",
    output_reprojected_mask_path: str = "",
    gradient_left_threshold: float = -0.04,
    gradient_mask_dilate: int = 0,
    dreamstereo_trainer=None,
    dreamstereo_args=None,
    dreamstereo_height: int = WANVACE_TRAIN_HEIGHT,
    dreamstereo_width: int = WANVACE_TRAIN_WIDTH,
    dreamstereo_num_frames: int = 9,
    dreamstereo_overlap_frames: int = 3,
    dreamstereo_context_scale: float = 1.0,
    dreamstereo_amp: bool = True,
    dreamstereo_feather_mask: bool = True,
    dreamstereo_feather_kernel: int = 15,
    output_enhanced_right_path: str = "",
):
    """
    主流程:
        depth -> positive Z
        -> 518x518 mesh
        -> UV texture from original RGB
        -> render right eye
        -> SBS export
    """
    if isinstance(depths, torch.Tensor):
        depths_np = depths.detach().cpu().float().numpy()
    else:
        depths_np = np.asarray(depths, dtype=np.float32)

    assert depths_np.ndim == 3, f"depths should be [N, H, W], got {depths_np.shape}"

    num_frames = min(len(raw_frames_rgb), depths_np.shape[0])
    raw_frames_rgb = raw_frames_rgb[:num_frames]
    depths_np = depths_np[:num_frames]

    raw_h, raw_w = raw_frames_rgb[0].shape[:2]

    if fx is None or fy is None or cx is None or cy is None:
        fx0, fy0, cx0, cy0 = make_default_intrinsics(raw_w, raw_h)
        fx = fx if fx is not None else fx0
        fy = fy if fy is not None else fy0
        cx = cx if cx is not None else cx0
        cy = cy if cy is not None else cy0

    print("[Render SBS]")
    print(f"  frames: {num_frames}")
    print(f"  raw size: {raw_w}x{raw_h}")
    print(f"  depth size: {depths_np.shape[2]}x{depths_np.shape[1]}")
    print(f"  fps: {fps}")
    print(f"  intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
    print(f"  baseline: {baseline}")
    print(f"  near/far: {near}/{far}")

    depth_h, depth_w = depths_np.shape[1:]
    faces_cache = build_grid_faces(depth_h, depth_w, device)
    uvs_cache = build_grid_uvs(depth_h, depth_w, device, flip_v=True)
    faces_uvs_cache = faces_cache.clone()

    right_frames = []
    m2svid_reprojected_frames = []
    m2svid_mask_frames = []
    dreamstereo_target_mask_frames = []

    for i in range(num_frames):
        frame_rgb = raw_frames_rgb[i]
        depth_i = depths_np[i]

        # 1. 在 depth 原始预测空间中计算 gradient_left_mask
        gradient_left_mask_518 = compute_gradient_left_mask_np(
            depth_i,
            threshold=gradient_left_threshold,
            attenuate_right_cols=10,
        )

        # 可选：膨胀 mask，让边缘修复区域更宽
        if gradient_mask_dilate > 0:
            kernel = np.ones((gradient_mask_dilate, gradient_mask_dilate), np.uint8)
            gradient_left_mask_518 = cv2.dilate(
                (gradient_left_mask_518 > 0.5).astype(np.uint8),
                kernel,
                iterations=1,
            ).astype(np.float32)

        # 2. 转成正深度用于 mesh 渲染
        z_i = convert_to_positive_depth(
            depth_pred=depth_i,
            near=near,
            far=far,
            percentile_screen=25.0,
        )

        # 3. 将 depth-space mask resize 到原图纹理大小
        raw_h, raw_w = frame_rgb.shape[:2]
        gradient_left_mask_raw = cv2.resize(
            gradient_left_mask_518,
            (raw_w, raw_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)

        t_render_frame0 = now_ms()
        need_m2svid_outputs = bool(output_reprojected_path) or bool(output_reprojected_mask_path)
        need_projected_mask = need_m2svid_outputs or (dreamstereo_trainer is not None) or (dreamstereo_args is not None)

        if need_projected_mask:
            right_rgb, projected_gradient_mask = render_right_view_pytorch3d(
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
                enable_depth_face_cut=enable_depth_face_cut,
                depth_edge_ratio=depth_edge_ratio,
                depth_edge_abs=depth_edge_abs,
                enable_hole_inpaint=enable_hole_inpaint,
                inpaint_radius=inpaint_radius,
                extra_mask_texture=gradient_left_mask_raw,
                return_extra_mask=True,
            )

            if need_m2svid_outputs:
                # M2SVid 的 reprojected video：mask 区域置黑
                right_for_m2svid = right_rgb.copy()
                right_for_m2svid[projected_gradient_mask > 0] = 0

                m2svid_reprojected_frames.append(right_for_m2svid)
                m2svid_mask_frames.append(projected_gradient_mask)

            if dreamstereo_trainer is not None or dreamstereo_args is not None:
                dreamstereo_target_mask_frames.append(projected_gradient_mask)

        else:
            right_rgb = render_right_view_pytorch3d(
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
                enable_depth_face_cut=enable_depth_face_cut,
                depth_edge_ratio=depth_edge_ratio,
                depth_edge_abs=depth_edge_abs,
                enable_hole_inpaint=enable_hole_inpaint,
                inpaint_radius=inpaint_radius,
            )
        t_render_frame1 = now_ms()

        print(
            f"[Time][RenderFrame] frame={i:06d}, "
            f"render_right_total={t_render_frame1 - t_render_frame0:.3f}ms"
        )

        right_frames.append(right_rgb)

        if (i + 1) % 10 == 0 or i == 0 or i == num_frames - 1:
            print(f"[Render] {i + 1}/{num_frames}")

    if dreamstereo_trainer is not None or dreamstereo_args is not None:
        # 进入 DreamStereo 前释放 PyTorch3D / depth 阶段留下的 CUDA 缓存，降低 WanVace 峰值显存。
        release_cuda_cache("before DreamStereo enhancement")

        if dreamstereo_trainer is None:
            # 推迟到 PyTorch3D 右目渲染完成并清缓存后再加载 WanVace，避免两阶段显存叠加。
            dreamstereo_args.wanvace_checkpoint = dreamstereo_args.dreamstereo_checkpoint
            dreamstereo_trainer = load_dreamstereo_for_inference(dreamstereo_args, device=device)

        # 使用训练好的 DreamStereo (WanVace) 只增强 target_mask 内的右目区域。
        # dreamstereo_target_mask_frames 保存的是每帧 projected_gradient_mask。
        if len(dreamstereo_target_mask_frames) != len(right_frames):
            raise RuntimeError(
                f"DreamStereo target mask collection failed: "
                f"right_frames={len(right_frames)}, masks={len(dreamstereo_target_mask_frames)}. "
                "This usually means projected masks were not requested during PyTorch3D rendering."
            )
        right_frames = enhance_right_frames_with_dreamstereo(
            right_frames_rgb=right_frames,
            target_masks=dreamstereo_target_mask_frames,
            trainer=dreamstereo_trainer,
            device=device,
            wanvace_height=dreamstereo_height,
            wanvace_width=dreamstereo_width,
            num_frames=dreamstereo_num_frames,
            overlap_frames=dreamstereo_overlap_frames,
            context_scale=dreamstereo_context_scale,
            feather_mask=dreamstereo_feather_mask,
            feather_kernel=dreamstereo_feather_kernel,
            amp=dreamstereo_amp,
        )

        if output_enhanced_right_path:
            write_rgb_video_ffmpeg(
                frames_rgb=right_frames,
                output_path=output_enhanced_right_path,
                fps=fps,
                crf=crf,
            )

    write_sbs_video_ffmpeg(
        left_frames_rgb=raw_frames_rgb,
        right_frames_rgb=right_frames,
        output_path=output_sbs_path,
        fps=fps,
        crf=crf,
    )

    if output_reprojected_path:
        write_rgb_video_ffmpeg(
            frames_rgb=m2svid_reprojected_frames,
            output_path=output_reprojected_path,
            fps=fps,
            crf=crf,
        )

    if output_reprojected_mask_path:
        write_gray_mask_video_ffmpeg(
            frames_gray=m2svid_mask_frames,
            output_path=output_reprojected_mask_path,
            fps=fps,
        )



# ============================================================
# 7. 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_video", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--fp16_decoder_checkpoint", type=str, default="")

    parser.add_argument("--encoder", type=str, default="vits")
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--d_input_size", type=int, default=350)
    parser.add_argument("--clip_length", type=int, default=7)
    parser.add_argument("--max_frames", type=int, default=-1)

    parser.add_argument("--save_depth_npy", type=str, default="")
    parser.add_argument("--save_depth_video", type=str, default="")
    parser.add_argument("--depth_video_grayscale", action="store_true")
    parser.add_argument("--normalize_per_frame", action="store_true")

    parser.add_argument("--save_sbs_video", type=str, default="")

    parser.add_argument("--fx", type=float, default=-1.0)
    parser.add_argument("--fy", type=float, default=-1.0)
    parser.add_argument("--cx", type=float, default=-1.0)
    parser.add_argument("--cy", type=float, default=-1.0)

    parser.add_argument("--baseline", type=float, default=0.06)
    parser.add_argument("--near", type=float, default=1.5)
    parser.add_argument("--far", type=float, default=20.0)

    parser.add_argument("--sbs_crf", type=int, default=18)

    parser.add_argument("--async_pipeline", action="store_true")

    parser.add_argument("--timing_csv", type=str, default="./outputs/async_timing.csv")
    parser.add_argument("--debug_thread_time", action="store_true")

    parser.add_argument("--infer_mode",type=str,
        default="full",
        choices=["full", "sliding"],
        help="Depth inference mode: full video as one clip, or sliding 7-frame clips.",
    )

    parser.add_argument(
        "--clip_stride",
        type=int,
        default=-1,
        help="Stride for sliding clip inference. <=0 means clip_length // 2.",
    )

    parser.add_argument(
        "--enable_depth_face_cut",
        action="store_true",
        help="Disable depth discontinuity face cutting.",
    )

    parser.add_argument(
        "--depth_edge_ratio",
        type=float,
        default=0.12,
        help="Relative depth difference threshold for cutting mesh faces.",
    )

    parser.add_argument(
        "--depth_edge_abs",
        type=float,
        default=-1.0,
        help="Absolute depth difference threshold for cutting mesh faces. <=0 means disabled.",
    )

    parser.add_argument(
        "--enable_hole_inpaint",
        action="store_true",
        help="Disable cv2.inpaint for holes after mesh rendering.",
    )

    parser.add_argument(
        "--inpaint_radius",
        type=int,
        default=3,
        help="cv2.inpaint radius for disocclusion holes.",
    )

    parser.add_argument(
        "--save_m2svid_reprojected_video",
        type=str,
        default="",
        help="Save right-view video with projected gradient_left_mask regions blacked out.",
    )

    parser.add_argument(
        "--save_m2svid_mask_video",
        type=str,
        default="",
        help="Save projected gradient_left_mask as grayscale mask video for M2SVid.",
    )

    parser.add_argument(
        "--gradient_left_threshold",
        type=float,
        default=-0.04,
        help="Threshold for gradient_left_mask: gradient_x < threshold.",
    )

    parser.add_argument(
        "--gradient_mask_dilate",
        type=int,
        default=0,
        help="Optional dilation kernel size for gradient_left_mask before projection. 0 disables dilation.",
    )

    parser.add_argument(
        "--dreamstereo_checkpoint",
        type=str,
        default="",
        help="Trained DreamStereo (WanVace) LoRA checkpoint saved by save_wanvace_checkpoint(). "
             "If set, the right view will be enhanced by DreamStereo (WanVace) instead of leaving it as raw DIBR.",
    )
    parser.add_argument(
        "--dreamstereo_num_frames",
        type=int,
        default=9,
        help="Number of frames WanVace processes per window. Should match training wanvace_num_frames.",
    )
    parser.add_argument(
        "--dreamstereo_overlap_frames",
        type=int,
        default=3,
        help="Number of overlapping frames between adjacent DreamStereo/WanVace sliding windows.",
    )
    parser.add_argument(
        "--dreamstereo_height",
        type=int,
        default=WANVACE_TRAIN_HEIGHT,
        help="WanVace inference height. Should match training wanvace_height.",
    )
    parser.add_argument(
        "--dreamstereo_width",
        type=int,
        default=WANVACE_TRAIN_WIDTH,
        help="WanVace inference width. Should match training wanvace_width.",
    )
    parser.add_argument(
        "--dreamstereo_context_scale",
        type=float,
        default=1.0,
        help="VACE context scale used by WanVace. Should match training wanvace_context_scale.",
    )
    parser.add_argument(
        "--dreamstereo_amp",
        action="store_true",
        default=True,
        help="Use CUDA bf16 autocast for DreamStereo (WanVace) inference.",
    )
    parser.add_argument(
        "--dreamstereo_fp32",
        dest="dreamstereo_amp",
        action="store_false",
        help="Disable autocast and run DreamStereo (WanVace) inference in fp32.",
    )
    parser.add_argument(
        "--dreamstereo_feather_mask",
        action="store_true",
        default=True,
        help="Use a soft feathered original-resolution mask when blending WanVace output. Recommended for smoother boundaries.",
    )
    parser.add_argument(
        "--disable_dreamstereo_feather_mask",
        dest="dreamstereo_feather_mask",
        action="store_false",
        help="Disable feathering and use a hard original-resolution mask for WanVace blending.",
    )
    parser.add_argument(
        "--dreamstereo_feather_kernel",
        type=int,
        default=15,
        help="Gaussian blur kernel size for feathered WanVace blending mask.",
    )

    # ---- WanVace 模型构造参数（需与 r2l2r_train_dreamstereo.py 训练时一致）----
    parser.add_argument("--wanvace_module", type=str, default="wan.vace")
    parser.add_argument("--wanvace_config_module", type=str, default="wan.configs.wan_t2v_1_3B")
    parser.add_argument("--wanvace_config_path", type=str, default="")
    parser.add_argument("--wanvace_config_name", type=str, default="t2v_1_3B")
    parser.add_argument("--wanvace_checkpoint_dir", type=str, default="./wan/checkpoints")
    parser.add_argument("--wanvace_device_id", type=int, default=0)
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
    parser.add_argument(
        "--save_enhanced_right_video",
        type=str,
        default="",
        help="Optional path to save enhanced right-eye-only RGB video.",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    if args.async_pipeline:
        run_async_pipeline(args)
        return

    # 1. 读取视频序列，并做训练同款预处理
    raw_frames_rgb, preprocessed_frames, fps = read_video_sequence(
        video_path=args.input_video,
        input_size=args.input_size,
        max_frames=args.max_frames,
    )

    # 2. 加载训练好的 student 模型
    student_model = load_student_model(
        checkpoint_path=args.checkpoint,
        device=device,
        encoder=args.encoder,
        fp16=args.fp16,
        fp16_decoder_checkpoint=args.fp16_decoder_checkpoint,
    )

    if args.infer_mode == "sliding":
        clip_stride = None if args.clip_stride <= 0 else args.clip_stride

        clips = make_sliding_clip_batches(
            preprocessed_frames=preprocessed_frames,
            clip_length=args.clip_length,
            stride=clip_stride,
            device=device,
        )

        depths = infer_prepared_clips_sliding(
            model=student_model,
            clips=clips,
            num_frames=preprocessed_frames.shape[0],
            d_input_size=args.d_input_size,
            fp16=args.fp16 if hasattr(args, "fp16") else False,
        )

    else:

        clips = make_clip_batches(
            preprocessed_frames=preprocessed_frames,
            clip_length=args.clip_length,
            device=device,
        )

        # 可选：真正执行推理，得到 [N, 518, 518]
        depths = infer_prepared_clips(
            model=student_model,
            clips=clips,
            num_frames=preprocessed_frames.shape[0],
            d_input_size=args.d_input_size,
            fp16=args.fp16,
        )

    # 深度已推理完成，后续不再需要 student / clip 输入；先释放，避免与 PyTorch3D / DreamStereo 显存叠加。
    try:
        student_model.cpu()
    except Exception:
        pass
    del student_model
    try:
        del clips
    except NameError:
        pass
    del preprocessed_frames
    release_cuda_cache("after depth inference, before rendering")

    # 6. 可选：用 PyTorch3D 渲染右目并导出 SBS
    if args.save_sbs_video:
        raw_h, raw_w = raw_frames_rgb[0].shape[:2]

        fx = None if args.fx <= 0 else args.fx
        fy = None if args.fy <= 0 else args.fy
        cx = None if args.cx <= 0 else args.cx
        cy = None if args.cy <= 0 else args.cy

        dreamstereo_trainer = None
        dreamstereo_args = args if args.dreamstereo_checkpoint else None

        render_sbs_from_depths(
            raw_frames_rgb=raw_frames_rgb,
            depths=depths,
            fps=fps,
            output_sbs_path=args.save_sbs_video,
            device=device,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            baseline=args.baseline,
            near=args.near,
            far=args.far,
            crf=args.sbs_crf,
            enable_depth_face_cut=args.enable_depth_face_cut,
            depth_edge_ratio=args.depth_edge_ratio,
            depth_edge_abs=None if args.depth_edge_abs <= 0 else args.depth_edge_abs,
            enable_hole_inpaint=not args.enable_hole_inpaint,
            inpaint_radius=args.inpaint_radius,
            output_reprojected_path=args.save_m2svid_reprojected_video,
            output_reprojected_mask_path=args.save_m2svid_mask_video,
            gradient_left_threshold=args.gradient_left_threshold,
            gradient_mask_dilate=args.gradient_mask_dilate,
            dreamstereo_trainer=dreamstereo_trainer,
            dreamstereo_args=dreamstereo_args,
            dreamstereo_height=args.dreamstereo_height,
            dreamstereo_width=args.dreamstereo_width,
            dreamstereo_num_frames=args.dreamstereo_num_frames,
            dreamstereo_overlap_frames=args.dreamstereo_overlap_frames,
            dreamstereo_context_scale=args.dreamstereo_context_scale,
            dreamstereo_amp=args.dreamstereo_amp,
            dreamstereo_feather_mask=args.dreamstereo_feather_mask,
            dreamstereo_feather_kernel=args.dreamstereo_feather_kernel,
            output_enhanced_right_path=args.save_enhanced_right_video,
        )

    




if __name__ == "__main__":
    main()