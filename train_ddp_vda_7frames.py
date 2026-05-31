import os
import time
import sys
import random
import math

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'depth_model'))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image
import torch.backends.cudnn as cudnn
from tqdm import tqdm

import cv2
import argparse
import numpy as np
from gmflow.geometry import *
from gmflow.gmflow import GMFlow
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights, raft_large, Raft_Large_Weights
import kornia

from depth_model.depth_anything_v2.dpt_time import DepthAnythingV2_Time
from depth_model.dataset import OpenVidVideoDataset
from depth_model.depth_anything_v2.dpt import DepthAnythingV2
from face import FaceChecker
from loss import *
from edge import get_lapalace_weight_map, depth_sober_gradient
from utils import *

current_dir = os.path.dirname(os.path.abspath(__file__))
VDA_ROOT = os.path.join(current_dir, "depth_model", "Video-Depth-Anything")
sys.path.insert(0, VDA_ROOT)
from video_depth_anything.video_depth import VideoDepthAnything


def main():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    global_rank = dist.get_rank()
    is_main_process = (global_rank == 0)

    # hyper-parameters
    BATCH_SIZE = 3
  
    STUDENT_CLIP_LENGTH = 7

    # VDA teacher 是否用 32 帧上下文推理
    ENABLE_VDA32_TEACHER = True
    VDA_TEACHER_CLIP_LENGTH = 32

    # Dataset 实际读取多少帧
    CLIP_LENGTH = VDA_TEACHER_CLIP_LENGTH if ENABLE_VDA32_TEACHER else STUDENT_CLIP_LENGTH
    # 从 VDA 32 帧中取三个 7 帧片段
    VDA32_STUDENT_SLICES = [
        (10, 17),
        (17, 24),
        (24, 31),
    ]

    TOTAL_STEPS = 10000
    INPUT_SIZE = 518
    D_INPUT_SIZE = 350
    LR = 5e-6  
    GT_FIRST_FRAME_PROB = 0.2
    CUT_SSIM_THRESHOLD = 0.45
    MSE_GRAD_ALPHA = 50.0
    MSE_BG_SUPPRESS_RATIO = 0.95
    MSE_LAST_COL_WEIGHT = 1.0
    STUDENT_LAST_COL_Q = 0.10
    OCR_TIME_WEIGHT = 5.0
    LOGO_TIME_WEIGHT = 5.0

    DATA_ROOT = "./data/video_data"
    SUBTITLE_METADATA_PATH = "./data/metadata/video_data_subtitles.json"
    PRETRAIN_PATH = "./depth_model/checkpoints/depth_anything_v2_vits.pth"
    TEACHER_PATH  = "./depth_model/Video-Depth-Anything/checkpoints/video_depth_anything_vitl.pth"

    ENABLE_LOGO_AUG = True
    LOGO_DIR = "./data/logo_dataset"
    
    writer = None
    training_start_time = time.strftime("%Y%m%d_%H%M%S")
    if is_main_process:
        log_dir = os.path.join("", training_start_time)
        writer = SummaryWriter(log_dir=log_dir)
        print(
            f"Start DDP training. Batch per GPU: {BATCH_SIZE}, "
            f"Dataset Clip: {CLIP_LENGTH}, "
            f"Student Clip: {STUDENT_CLIP_LENGTH}, "
            f"VDA32 Teacher: {ENABLE_VDA32_TEACHER}"
        )

    
    cudnn.enabled = True
    cudnn.benchmark = True
    rgb_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    rgb_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)

    dataset = OpenVidVideoDataset(
        data_root=DATA_ROOT,
        clip_length=CLIP_LENGTH,
        input_size=INPUT_SIZE,

        subtitle_metadata_path=SUBTITLE_METADATA_PATH,
        subtitle_prob=0.4,
        clean_only=True,

        logo_dir=LOGO_DIR if ENABLE_LOGO_AUG else None,
        logo_prob=0.4,
        logo_min_width_ratio=0.04,
        logo_max_width_ratio=0.10,
        logo_max_height_ratio=0.10,
        logo_margin_ratio=0.03,
    )
    
    sampler = DistributedSampler(dataset, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler, 
        num_workers=2, 
        prefetch_factor=2,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True
    )

    
    # Student 
    student_model = DepthAnythingV2_Time(encoder='vits')
    ret = student_model.load_state_dict(torch.load(PRETRAIN_PATH, map_location="cpu"), strict=False)
    student_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student_model)
    student_model = student_model.to(device)
    student_model.train()
    # DDP
    student_model = DDP(student_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # Teacher model and other auxiliary models
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    }
    if INPUT_SIZE % 14 != 0:
        raise ValueError(f"VideoDepthAnything requires INPUT_SIZE to be a multiple of 14, got {INPUT_SIZE}")

    TEACHER_ENCODER = "vitl"
    TEACHER_METRIC = False
    teacher_model = VideoDepthAnything(
        **model_configs[TEACHER_ENCODER],
        metric=TEACHER_METRIC,
    )
    teacher_model.load_state_dict(torch.load(TEACHER_PATH, map_location='cpu'), strict=True)
    teacher_model = teacher_model.to(device).eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    face_model = FaceChecker(str(device))
    
    flow_model = GMFlow(
        feature_channels=128, num_scales=1, upsample_factor=8, num_head=1,
        attention_type='swin', ffn_dim_expansion=4, num_transformer_layers=6,
    ).to(device)
    weights = torch.load('./gmflow/checkpoints/gmflow_sintel-0c07dcb3.pth', map_location='cpu')
    flow_model.load_state_dict(weights['model'] if 'model' in weights else weights, strict=True)
    flow_model.eval()

    optimizer = AdamW(
        [p for p in student_model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=1e-6,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_STEPS, eta_min=LR / 20.0)

    global_step = 0
    epoch = 0
    running_losses = {
        'total':0, 'depth':0, 'fg_grad':0, 'face':0, 'lap':0, 'temp':0, 'text':0, 'logo':0
    }
    
    if is_main_process:
        pbar = tqdm(total=TOTAL_STEPS)
    
    while global_step < TOTAL_STEPS:
        sampler.set_epoch(epoch)
        
        for batch_data in dataloader:
            if global_step >= TOTAL_STEPS: break

            rgb = batch_data['rgb'].to(device, non_blocking=True).float()
            B, T, _, H, W = rgb.shape
            if H != INPUT_SIZE or W != INPUT_SIZE:
                raise ValueError(f"Expected dataset rgb size {INPUT_SIZE}x{INPUT_SIZE}, got {H}x{W}")
            rgb_pre = (rgb / 255.0 - rgb_mean) / rgb_std

            textmask = batch_data.get('textmask')
            if textmask is None:
                textmask = torch.zeros(B, T, INPUT_SIZE, INPUT_SIZE, device=device)
            else:
                textmask = textmask.to(device, non_blocking=True).float()

            logomask = batch_data.get('logomask')
            if logomask is None:
                logomask = torch.zeros(B, T, INPUT_SIZE, INPUT_SIZE, device=device)
            else:
                logomask = logomask.to(device, non_blocking=True).float()

            optimizer.zero_grad()
    
            with torch.no_grad():
                src_h, src_w = 16 * math.ceil(INPUT_SIZE / 16), 16 * math.ceil(INPUT_SIZE / 16)
                rgb_bt = rgb.reshape(B*T, 3, H, W)
                if H == src_h and W == src_w:
                    rgb_sq = rgb_bt.clamp(0, 255)
                else:
                    rgb_sq = F.interpolate(rgb_bt, size=(src_h, src_w), mode='bicubic', align_corners=False, antialias=True).clamp(0, 255)
                assert torch.min(rgb_sq) >= 0 and 1 < torch.max(rgb_sq) <= 255
                rgb_sq = rgb_sq.view(B, T, 3, src_h, src_w)
                curr_rgb = rgb_sq[:, 1:].reshape(B*(T-1), 3, src_h, src_w)
                prev_rgb = rgb_sq[:, :-1].reshape(B*(T-1), 3, src_h, src_w)
                
                results_dict = flow_model(
                    prev_rgb, curr_rgb,
                    attn_splits_list=[2],     
                    corr_radius_list=[-1],    
                    prop_radius_list=[-1],
                    pred_bidir_flow=True,
                )
                final_flow = results_dict['flow_preds'][-1]
                flow_fwd, flow_bwd = final_flow[:B*(T-1)], final_flow[B*(T-1):]
                flow_h, flow_w = flow_fwd.shape[-2], flow_fwd.shape[-1]

                flow_fwd = F.interpolate(flow_fwd, size=(INPUT_SIZE, INPUT_SIZE), mode='bilinear', align_corners=False)
                flow_bwd = F.interpolate(flow_bwd, size=(INPUT_SIZE, INPUT_SIZE), mode='bilinear', align_corners=False)

                flow_fwd[:, 0] *= (INPUT_SIZE / flow_w)
                flow_bwd[:, 0] *= (INPUT_SIZE / flow_w)
                flow_fwd[:, 1] *= (INPUT_SIZE / flow_h)
                flow_bwd[:, 1] *= (INPUT_SIZE / flow_h)

                if H == INPUT_SIZE and W == INPUT_SIZE:
                    rgb_resized = rgb_bt.clamp(0, 255)
                else:
                    rgb_resized = F.interpolate(rgb_bt, size=(INPUT_SIZE, INPUT_SIZE), mode='bicubic', align_corners=False, antialias=True)
                    rgb_resized = torch.clamp(rgb_resized, 0, 255)

                face_mask = face_model.get_face_mask(rgb_resized)

                rgb_resized = rgb_resized.view(B, T, 3, INPUT_SIZE, INPUT_SIZE)
                
                TEACHER_FP32 = False
                with torch.autocast(device_type='cuda', enabled=(not TEACHER_FP32)):
                    teacher_depth = teacher_model(rgb_pre)  # [B, T, INPUT_SIZE, INPUT_SIZE]
                teacher_depth = teacher_depth.float().reshape(B*T, 1, INPUT_SIZE, INPUT_SIZE)
                assert teacher_depth.shape == (B*T, 1, INPUT_SIZE, INPUT_SIZE)
                
                textmask3d = textmask.reshape(B*T, INPUT_SIZE, INPUT_SIZE).clamp(0.0, 1.0)
                logomask3d = logomask.reshape(B*T, INPUT_SIZE, INPUT_SIZE).clamp(0.0, 1.0)

                overlaymask3d = torch.maximum(textmask3d, logomask3d)
                overlaymask4d = overlaymask3d.unsqueeze(1)

                if overlaymask4d.sum() > 0:
                    fill_value = torch.maximum(
                        (teacher_depth * overlaymask4d).max(),
                        torch.tensor(1.0, device=device, dtype=teacher_depth.dtype),
                    )
                    teacher_depth = teacher_depth * (1.0 - overlaymask4d) + fill_value * overlaymask4d

                teacher_ssi = std_normalize(teacher_depth.squeeze(1))
                foreground_mask, background_region_large, _ = background_region_mask(teacher_depth.squeeze(1))
                gt_flag = build_random_gt_flag(
                    batch_size=B,
                    clip_length=T,
                    device=device,
                    first_frame_prob=GT_FIRST_FRAME_PROB,
                )
                pair_ssim, pair_cut_mask, pair_keep_weight = build_pair_cut_mask_from_rgb(
                    rgb_resized,
                    ssim_threshold=CUT_SSIM_THRESHOLD,
                )
                gt_mask = gt_flag[:, :, None, None].expand(B, T, INPUT_SIZE, INPUT_SIZE).reshape(B*T, INPUT_SIZE, INPUT_SIZE)
                mse_weight_map = build_mse_weight_map(
                    rgb_resized.view(B*T, 3, INPUT_SIZE, INPUT_SIZE),
                    background_region_large,
                    bg_suppress_ratio=MSE_BG_SUPPRESS_RATIO,
                    grad_alpha=MSE_GRAD_ALPHA,
                    last_col_weight=MSE_LAST_COL_WEIGHT,
                )

                lap_w = get_lapalace_weight_map(rgb_resized.view(B*T, 3, INPUT_SIZE, INPUT_SIZE) / 255.0, teacher_depth)
                time_weight_map = (
                    1.0
                    + textmask[:, 1:].reshape(B*(T-1), 1, INPUT_SIZE, INPUT_SIZE) * OCR_TIME_WEIGHT
                    + logomask[:, 1:].reshape(B*(T-1), 1, INPUT_SIZE, INPUT_SIZE) * LOGO_TIME_WEIGHT
                )

            
            pred_depth_stack = student_model(rgb_pre, D_INPUT_SIZE, D_INPUT_SIZE, pair_cut_mask=pair_cut_mask)
            assert pred_depth_stack.shape == (B, T, 1, INPUT_SIZE, INPUT_SIZE)
            pred_ssi = std_normalize(pred_depth_stack.view(B*T, INPUT_SIZE, INPUT_SIZE))
            pred_ssi = clamp_last_column_to_quantile(pred_ssi, q=STUDENT_LAST_COL_Q)
            pred_ssi = pred_ssi.view(B, T, 1, INPUT_SIZE, INPUT_SIZE)

            # MSE
            l_mse = torch.tensor(0.0, device=device)
            l_mse = 20 * depth_mse_loss(
                pred_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                teacher_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                mask=gt_mask,
                weight=mse_weight_map,
            )

            # foreground
            l_fg_grad = torch.tensor(0.0, device=device)
            l_fg_grad = 20 * gt_gradient_mse(
                pred_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                teacher_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                foreground_mask.view(B*T, INPUT_SIZE, INPUT_SIZE) * gt_mask,
            )

            # face
            l_face = torch.tensor(0.0, device=device)
            if face_mask.sum() > 0:
                l_face = 400 * gt_gradient_mse(
                    pred_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                    teacher_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                    face_mask.view(B*T, INPUT_SIZE, INPUT_SIZE) * gt_mask,
                )

            # laplace
            l_lap = torch.tensor(0.0, device=device)
            stu = depth_sober_gradient(pred_ssi.view(B*T, 1, INPUT_SIZE, INPUT_SIZE))
            l_lap = 150 * laplace_loss(lap_w, stu)

            # synthetic subtitle plane consistency
            l_text = torch.tensor(0.0, device=device)
            if textmask3d.sum() > 0:
                l_text = 10 * batch_plane_consistency_loss(
                    pred_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                    textmask3d,
                )

            # synthetic logo plane consistency
            l_logo = torch.tensor(0.0, device=device)
            if logomask3d.sum() > 0:
                l_logo = 10 * batch_plane_consistency_loss(
                    pred_ssi.view(B*T, INPUT_SIZE, INPUT_SIZE),
                    logomask3d,
                )

            # optical flow
            l_temp = torch.tensor(0.0, device=device)
            l_temp = 150 * temporloss(
                pred_curr_std=(pred_ssi[:, 1:]).reshape(B*(T-1), 1, INPUT_SIZE, INPUT_SIZE),
                pred_prev_orig=(pred_depth_stack[:, :-1]).reshape(B*(T-1), 1, INPUT_SIZE, INPUT_SIZE), 
                fwd_flow=flow_fwd, bwd_flow=flow_bwd,
                pair_weight=pair_keep_weight,
                time_weight_map=time_weight_map,
            )  

            total_loss = l_mse + l_fg_grad + l_face + l_lap + l_text + l_logo + l_temp
        
            
            running_losses['total'] += total_loss.item()
            running_losses['depth'] += l_mse.item()
            running_losses['fg_grad'] += l_fg_grad.item()
            running_losses['face'] += l_face.item()
            running_losses['lap'] += l_lap.item()
            running_losses['text'] += l_text.item()
            running_losses['logo'] += l_logo.item()
            running_losses['temp']  += l_temp.item()

            total_loss.backward()
            # torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1

            if is_main_process:
                pbar.update(1)
                if global_step % 10 == 0:
                    denom = 10.0
                    writer.add_scalar('Loss/Total', running_losses['total']/denom, global_step)
                    writer.add_scalar('Loss/Depth', running_losses['depth']/denom, global_step)
                    writer.add_scalar('Loss/FG_Grad', running_losses['fg_grad']/denom, global_step)
                    writer.add_scalar('Loss/Face', running_losses['face']/denom, global_step)
                    writer.add_scalar('Loss/Lap', running_losses['lap']/denom, global_step)
                    writer.add_scalar('Loss/Text', running_losses['text']/denom, global_step)
                    writer.add_scalar('Loss/Logo', running_losses['logo']/denom, global_step)
                    writer.add_scalar('Loss/Temp',  running_losses['temp']/denom, global_step)

                    pbar.set_postfix({
                        "T": f"{running_losses['total']/denom:.3f}",
                        "D": f"{running_losses['depth']/denom:.3f}",
                        "FG": f"{running_losses['fg_grad']/denom:.3f}",
                        "FACE": f"{running_losses['face']/denom:.3f}",
                        "LAP": f"{running_losses['lap']/denom:.3f}",
                        "TXT": f"{running_losses['text']/denom:.3f}",
                        "LOGO": f"{running_losses['logo']/denom:.3f}",
                        "Tmp": f"{running_losses['temp']/denom:.3f}",
                    })
                    for k in running_losses: running_losses[k] = 0.0

                if global_step % 500 == 0:
                    save_dir = os.path.join("storage/zjh/checkpoints", training_start_time)
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, f"student_step_{global_step}.pth")
                    torch.save(student_model.module.state_dict(), save_path)
                    print(f"\nSaved checkpoint to {save_path}")

        epoch += 1 

    if is_main_process:
        writer.close()
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
