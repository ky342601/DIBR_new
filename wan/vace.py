# WanVace dense one-step LoRA training wrapper with decoded training outputs
#
# Usage idea:
#   trainer = WanVaceDenseOneStepTrainer(config, checkpoint_dir, device_id=0)
#   out = trainer.training_step(
#       input_frames=[cond_video],        # each: [3,T,H,W], range [-1,1]
#       input_masks=[repair_mask],        # each: [1,T,H,W], range [0,1]
#       target_frames=[target_video],     # each: [3,T,H,W], range [-1,1]
#       input_ref_images=None,
#       decode_outputs=True,
#       compute_latent_loss=False,
#   )
#   image_loss = your_loss(out["video_pred"], out["video_target"], ...)
#   image_loss.backward()
#
# This file assumes it lives in the same package/runtime as the original WanVace class,
# so names such as WanT2V, T5EncoderModel, WanVAE, VaceWanModel, shard_model,
# VaceVideoProcessor, amp, dist, F, torch, os, math, logging, types, partial,
# contextmanager, etc. are available exactly as in the original WanVace implementation.

import math
import os
import random
import sys
import types
import logging
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA wrapper for nn.Linear.

    The original Linear is kept frozen as `base_layer`; only lora_down/lora_up
    are trainable. Initial delta is zero, so the wrapped layer starts identical
    to the original checkpoint:

        y = W x + scale * B(Ax)
    """

    def __init__(self, base_layer: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear can only wrap nn.Linear, got {type(base_layer)}")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()

        self.lora_down = nn.Linear(base_layer.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base_layer.out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        return self.base_layer(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scale


def freeze_module(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)


def _get_parent_module(root: nn.Module, module_name: str):
    parts = module_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _is_attention_linear(name: str) -> bool:
    """
    判断是否是主干 attention 的投影 Linear。
    Wan 主干 attention Linear 的真实名字形如：
        blocks.N.self_attn.q / .k / .v / .o
        blocks.N.cross_attn.q / .k / .v / .o / .k_img / .v_img
    用「父模块名 + 末段名精确匹配」，避免单字母子串误伤
    (例如 vace_patch_embedding 里的 'v'、各种含 'o'/'proj' 的无关层)。
    """
    lname = name.lower()
    # 必须落在 attention 子模块下
    if not (".self_attn." in lname or ".cross_attn." in lname):
        return False
    # 末段必须是确切的投影层名
    leaf = lname.split(".")[-1]
    return leaf in ("q", "k", "v", "o", "k_img", "v_img")


def _is_ffn_linear(name: str) -> bool:
    lname = name.lower()
    ffn_tokens = ("ffn", "mlp", "feed_forward", "feedforward")
    return any(t in lname for t in ffn_tokens)


def inject_lora_into_model(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    train_attention_lora: bool = True,
    train_ffn_lora: bool = False,
):
    """Inject LoRA into attention Linear layers and optionally FFN Linear layers."""
    replaced = []
    named_modules = list(model.named_modules())
    for name, module in named_modules:
        if not isinstance(module, nn.Linear):
            continue
        # 跳过 vace 分支,它走全参训练,不需要 LoRA
        if "vace" in name.lower():
            continue
        should_replace = (train_attention_lora and _is_attention_linear(name)) or (train_ffn_lora and _is_ffn_linear(name))
        if not should_replace:
            continue
        parent, child_name = _get_parent_module(model, name)
        wrapped = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        setattr(parent, child_name, wrapped)
        replaced.append(name)
    return replaced


def unfreeze_parameters_by_keywords(module: nn.Module, keywords):
    keywords = tuple(k.lower() for k in (keywords or ()))
    names = []
    if not keywords:
        return names
    for name, p in module.named_parameters():
        lname = name.lower()
        if any(k in lname for k in keywords):
            p.requires_grad_(True)
            names.append(name)
    return names


def lora_parameter_names(module: nn.Module):
    return {
        name
        for name, _ in module.named_parameters()
        if ".lora_down." in name or ".lora_up." in name
    }


class WanVaceDenseOneStepTrainer(WanT2V):
    """
    Dense one-step LoRA training version of WanVace.

    Main behavior:
      1. Fixed input_prompt = ""; T5 context is cached.
      2. T5 and VAE are frozen by default.
      3. Original DiT/VACE weights are frozen, except injected LoRA and optional
         VACE condition-related layers.
      4. training_step can return decoded x0_pred/x0 videos. The decoded
         prediction keeps gradient to DiT LoRA through the frozen VAE decoder,
         so external image-space losses can be backpropagated normally.

    Expected input convention:
      input_frames:     list[Tensor], each [3,T,H,W], condition video, range [-1,1]
      input_masks:      list[Tensor], each [1,T,H,W], repair mask, range [0,1]
      target_frames:    list[Tensor], each [3,T,H,W], clean target video, range [-1,1]
      input_ref_images: optional list, usually None for DIBR repair training
    """

    def __init__(
        self,
        config,
        checkpoint_dir,
        device_id=0,
        rank=0,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
        train_text_encoder=False,
        train_vae=False,
        lora_rank=8,
        lora_alpha=16.0,
        lora_dropout=0.0,
        train_attention_lora=True,
        train_ffn_lora=False,
        train_vace_condition_layers=True,
        vace_train_keywords=("vace", "vace_blocks", "vace_context"),
        empty_prompt="",
        one_step_shift=5.0,
        one_step_solver="unipc",
        one_step_timestep=None,
        # Timestep sampling for dense one-step training.
        # Sampling side only controls probability mass over the full trajectory.
        # It does NOT shift timestep itself. The timestep -> sigma curve below
        # uses one_step_shift, matching the shifted scheduler used at inference.
        timestep_sampling="logit_normal",
        timestep_logit_mean=1.0,
        timestep_logit_std=1.0,
        timestep_uniform_mix=0.05,
        timestep_min=0.0,
        timestep_max=1.0,
    ):
        self.device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.rank = rank
        self.t5_cpu = t5_cpu
        self.empty_prompt = empty_prompt
        self.one_step_shift = one_step_shift
        self.one_step_solver = one_step_solver
        self.one_step_timestep = one_step_timestep

        self.timestep_sampling = str(timestep_sampling)
        self.timestep_logit_mean = float(timestep_logit_mean)
        self.timestep_logit_std = float(timestep_logit_std)
        self.timestep_uniform_mix = float(timestep_uniform_mix)
        self.timestep_min = float(timestep_min)
        self.timestep_max = float(timestep_max)

        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype

        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.train_attention_lora = bool(train_attention_lora)
        self.train_ffn_lora = bool(train_ffn_lora)
        self.train_vace_condition_layers = bool(train_vace_condition_layers)
        self.vace_train_keywords = tuple(vace_train_keywords or ())

        shard_fn = partial(shard_model, device_id=device_id)

        self.text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device("cpu"),
            checkpoint_path=os.path.join(checkpoint_dir, config.t5_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.t5_tokenizer),
            shard_fn=None,
        )

        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.vae = WanVAE(
            vae_pth=os.path.join(checkpoint_dir, config.vae_checkpoint),
            device=self.device,
        )

        logging.info(f"Creating LoRA-trainable VaceWanModel from {checkpoint_dir}")
        self.model = VaceWanModel.from_pretrained(checkpoint_dir)

        if use_usp:
            from xfuser.core.distributed import get_sequence_parallel_world_size
            from .distributed.xdit_context_parallel import (
                usp_attn_forward,
                usp_dit_forward,
                usp_dit_forward_vace,
            )
            for block in self.model.blocks:
                block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
            for block in self.model.vace_blocks:
                block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
            self.model.forward = types.MethodType(usp_dit_forward, self.model)
            self.model.forward_vace = types.MethodType(usp_dit_forward_vace, self.model)
            self.sp_size = get_sequence_parallel_world_size()
        else:
            self.sp_size = 1

        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if dit_fsdp:
            self.model = shard_fn(self.model)
        else:
            self.model.to(self.device)

        self.text_encoder.model.eval()
        if hasattr(self.vae, "model"):
            self.vae.model.eval()

        for p in self.text_encoder.model.parameters():
            p.requires_grad_(bool(train_text_encoder))
        if hasattr(self.vae, "model"):
            for p in self.vae.model.parameters():
                p.requires_grad_(bool(train_vae))

        # Freeze decoder too. It remains differentiable w.r.t. its input latent,
        # but its own parameters will not receive/update gradients.
        freeze_module(self.vae.model if hasattr(self.vae, "model") else self.vae)
        if train_vae and hasattr(self.vae, "model"):
            for p in self.vae.model.parameters():
                p.requires_grad_(True)

        freeze_module(self.model)

        self.lora_replaced_modules = []
        if self.lora_rank > 0 and (train_attention_lora or train_ffn_lora):
            self.lora_replaced_modules = inject_lora_into_model(
                self.model,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                dropout=self.lora_dropout,
                train_attention_lora=train_attention_lora,
                train_ffn_lora=train_ffn_lora,
            )

        self.vace_trainable_parameters = []
        if self.train_vace_condition_layers:
            self.vace_trainable_parameters = unfreeze_parameters_by_keywords(
                self.model,
                self.vace_train_keywords,
            )

        self.lora_trainable_parameters = lora_parameter_names(self.model)
        for name, p in self.model.named_parameters():
            if name in self.lora_trainable_parameters:
                p.requires_grad_(True)

        self.model.train()

        self.sample_neg_prompt = config.sample_neg_prompt
        self._empty_context_cache = None

        self.vid_proc = VaceVideoProcessor(
            downsample=tuple([x * y for x, y in zip(config.vae_stride, self.patch_size)]),
            min_area=720 * 1280,
            max_area=720 * 1280,
            min_fps=config.sample_fps,
            max_fps=config.sample_fps,
            zero_start=True,
            seq_len=75600,
            keep_last=True,
        )

        self.print_trainable_summary()

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]


    def trainable_named_parameters(self):
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def print_trainable_summary(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        lora_num = sum(
            p.numel()
            for n, p in self.model.named_parameters()
            if p.requires_grad and (".lora_down." in n or ".lora_up." in n)
        )
        vace_num = trainable - lora_num
        logging.info(
            f"[LoRA fine-tune] replaced Linear modules: {len(self.lora_replaced_modules)}, "
            f"trainable params: {trainable}/{total} ({100.0 * trainable / max(total, 1):.4f}%), "
            f"LoRA params: {lora_num}, VACE/original trainable params: {vace_num}"
        )

    def get_trainable_state_dict(self):
        return {
            name: p.detach().cpu()
            for name, p in self.model.named_parameters()
            if p.requires_grad
        }

    def load_trainable_state_dict(self, state_dict, strict=False):
        own = dict(self.model.named_parameters())
        missing, unexpected = [], []
        for name, value in state_dict.items():
            if name not in own:
                unexpected.append(name)
                continue
            own[name].data.copy_(value.to(device=own[name].device, dtype=own[name].dtype))
        if strict:
            expected = {name for name, p in self.model.named_parameters() if p.requires_grad}
            missing = sorted(expected - set(state_dict.keys()))
            if missing or unexpected:
                raise RuntimeError(f"Missing trainable keys: {missing}; unexpected keys: {unexpected}")
        return missing, unexpected

    def save_trainable_checkpoint(self, path, step=None, extra=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "step": step,
                "trainable": self.get_trainable_state_dict(),
                "lora_rank": self.lora_rank,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "train_ffn_lora": self.train_ffn_lora,
                "train_vace_condition_layers": self.train_vace_condition_layers,
                "vace_train_keywords": self.vace_train_keywords,
                "timestep_sampling": self.timestep_sampling,
                "timestep_logit_mean": self.timestep_logit_mean,
                "timestep_logit_std": self.timestep_logit_std,
                "one_step_shift": self.one_step_shift,
                "timestep_uniform_mix": self.timestep_uniform_mix,
                "timestep_min": self.timestep_min,
                "timestep_max": self.timestep_max,
                "extra": extra or {},
            },
            path,
        )

    def load_trainable_checkpoint(self, path, strict=False):
        ckpt = torch.load(path, map_location="cpu")
        state = ckpt["trainable"] if isinstance(ckpt, dict) and "trainable" in ckpt else ckpt
        return self.load_trainable_state_dict(state, strict=strict)

    # -------------------------
    # Original VACE encoders
    # -------------------------
    def vace_encode_frames(self, frames, ref_images, masks=None, vae=None):
        vae = self.vae if vae is None else vae
        if ref_images is None:
            ref_images = [None] * len(frames)
        else:
            assert len(frames) == len(ref_images)

        if masks is None:
            latents = vae.encode(frames)
        else:
            masks = [torch.where(m > 0.5, 1.0, 0.0) for m in masks]
            inactive = [i * (1 - m) + 0 * m for i, m in zip(frames, masks)]
            reactive = [i * m + 0 * (1 - m) for i, m in zip(frames, masks)]
            inactive = vae.encode(inactive)
            reactive = vae.encode(reactive)
            latents = [torch.cat((u, c), dim=0) for u, c in zip(inactive, reactive)]

        cat_latents = []
        for latent, refs in zip(latents, ref_images):
            if refs is not None:
                if masks is None:
                    ref_latent = vae.encode(refs)
                else:
                    ref_latent = vae.encode(refs)
                    ref_latent = [torch.cat((u, torch.zeros_like(u)), dim=0) for u in ref_latent]
                assert all([x.shape[1] == 1 for x in ref_latent])
                latent = torch.cat([*ref_latent, latent], dim=1)
            cat_latents.append(latent)
        return cat_latents

    def vace_encode_masks(self, masks, ref_images=None, vae_stride=None):
        vae_stride = self.vae_stride if vae_stride is None else vae_stride
        if ref_images is None:
            ref_images = [None] * len(masks)
        else:
            assert len(masks) == len(ref_images)

        result_masks = []
        for mask, refs in zip(masks, ref_images):
            c, depth, height, width = mask.shape
            new_depth = int((depth + 3) // vae_stride[0])
            height = 2 * (int(height) // (vae_stride[1] * 2))
            width = 2 * (int(width) // (vae_stride[2] * 2))

            mask = mask[0, :, :, :]
            mask = mask.view(depth, height, vae_stride[1], width, vae_stride[1])
            mask = mask.permute(2, 4, 0, 1, 3)
            mask = mask.reshape(vae_stride[1] * vae_stride[2], depth, height, width)

            mask = F.interpolate(
                mask.unsqueeze(0),
                size=(new_depth, height, width),
                mode="nearest-exact",
            ).squeeze(0)

            if refs is not None:
                length = len(refs)
                mask_pad = torch.zeros_like(mask[:, :length, :, :])
                mask = torch.cat((mask_pad, mask), dim=1)
            result_masks.append(mask)
        return result_masks

    def vace_latent(self, z, m):
        return [torch.cat([zz, mm], dim=0) for zz, mm in zip(z, m)]

    def decode_latent(self, zs, ref_images=None, vae=None):
        vae = self.vae if vae is None else vae
        if ref_images is None:
            ref_images = [None] * len(zs)
        else:
            assert len(zs) == len(ref_images)

        trimed_zs = []
        for z, refs in zip(zs, ref_images):
            if refs is not None:
                z = z[:, len(refs):, :, :]
            trimed_zs.append(z)
        return vae.decode(trimed_zs)

    def _to_device_list(self, xs, dtype=None):
        if xs is None:
            return None
        out = []
        for x in xs:
            if x is None:
                out.append(None)
            else:
                x = x.to(self.device)
                if dtype is not None:
                    x = x.to(dtype=dtype)
                out.append(x)
        return out

    @torch.no_grad()
    def get_empty_context(self, refresh=False):
        if self._empty_context_cache is not None and not refresh:
            return [x.to(self.device) for x in self._empty_context_cache]

        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([self.empty_prompt], self.device)
            self.text_encoder.model.cpu()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            context = self.text_encoder([self.empty_prompt], torch.device("cpu"))
            context = [t.to(self.device) for t in context]

        self._empty_context_cache = [t.detach().cpu() for t in context]
        return [x.to(self.device) for x in self._empty_context_cache]

    @torch.no_grad()
    def encode_target_latent(self, target_frames, input_ref_images=None):
        if input_ref_images is None:
            input_ref_images = [None] * len(target_frames)
        return self.vae.encode(target_frames)

    @torch.no_grad()
    def encode_vace_context(self, input_frames, input_masks, input_ref_images=None):
        if input_ref_images is None:
            input_ref_images = [None] * len(input_frames)
        z0 = self.vace_encode_frames(input_frames, input_ref_images, masks=input_masks)
        m0 = self.vace_encode_masks(input_masks, input_ref_images)
        z = self.vace_latent(z0, m0)
        return z0, z

    def compute_seq_len(self, latent_shape):
        _, t, h, w = latent_shape
        return math.ceil((h * w) / (self.patch_size[1] * self.patch_size[2]) * t / self.sp_size) * self.sp_size

    def _shift_unit_interval(self, u: torch.Tensor, shift: float | None = None) -> torch.Tensor:
        """
        Shift a value in [0, 1] using the same monotonic curve as the inference
        scheduler shift:

            sigma = s * u / (1 + (s - 1) * u)

        Here this function is used only for timestep -> sigma conversion, not
        for timestep sampling. This avoids double-shifting:
          - sampling chooses which timesteps are seen more often;
          - sigma_from_timestep defines the noise curve for a chosen timestep.
        """
        s = max(float(self.one_step_shift if shift is None else shift), 1e-6)
        u = u.clamp(0.0, 1.0)
        if abs(s - 1.0) < 1e-6:
            return u
        return (s * u) / (1.0 + (s - 1.0) * u)

    def _sigma_from_timestep(self, timestep: torch.Tensor, dtype=None, device=None) -> torch.Tensor:
        """
        Convert integer timestep to shifted sigma.

        The unshifted normalized timestep is:
            u = timestep / (num_train_timesteps - 1)

        The actual noise strength used for training is:
            sigma = shift(u, one_step_shift)

        This keeps training's timestep->noise curve aligned with the shifted
        inference scheduler, while the sampler itself can still use pure
        logit-normal to bias probability mass toward high-noise timesteps.
        """
        if device is None:
            device = timestep.device
        if dtype is None:
            dtype = torch.float32
        u = timestep.to(device=device, dtype=dtype) / max(float(self.num_train_timesteps - 1), 1.0)
        return self._shift_unit_interval(u, shift=self.one_step_shift)

    def sample_training_timestep(self, device, batch_size=1):
        """
        Sample training timesteps for dense one-step training.

        Supported modes:
          - "uniform":
                Full-range uniform sampling.
          - "logit_normal":
                u = sigmoid(N(mean, std)); mean > 0 biases probability mass
                toward high-noise timesteps without shifting timestep itself.

        timestep_uniform_mix keeps a small probability of exact uniform samples,
        so training still covers the full trajectory and generalizes better.

        Important:
          Sampling side does not apply scheduler shift. The shift is applied only
          by _sigma_from_timestep() when constructing x_t and recovering x0.
        """
        if self.one_step_timestep is not None:
            return torch.full((batch_size,), int(self.one_step_timestep), device=device, dtype=torch.long)

        mode = self.timestep_sampling.lower()
        uniform_mix = min(max(float(self.timestep_uniform_mix), 0.0), 1.0)

        def sample_uniform():
            return torch.rand(batch_size, device=device, dtype=torch.float32)

        if mode == "uniform":
            u = sample_uniform()
        elif mode in ("logit_normal", "logit-normal", "logitnormal"):
            z = torch.randn(batch_size, device=device, dtype=torch.float32)
            u = torch.sigmoid(z * self.timestep_logit_std + self.timestep_logit_mean)
        elif mode in ("shifted_uniform", "logit_normal_shifted", "logit-normal-shifted", "shifted_logit_normal"):
            # Backward-compatible aliases. They intentionally DO NOT shift u here;
            # timestep->sigma shift is handled by _sigma_from_timestep().
            if "uniform" in mode:
                u = sample_uniform()
            else:
                z = torch.randn(batch_size, device=device, dtype=torch.float32)
                u = torch.sigmoid(z * self.timestep_logit_std + self.timestep_logit_mean)
        else:
            raise ValueError(
                f"Unsupported timestep_sampling={self.timestep_sampling!r}. "
                "Use 'uniform' or 'logit_normal'."
            )

        if uniform_mix > 0:
            mix_mask = torch.rand(batch_size, device=device, dtype=torch.float32) < uniform_mix
            u_uniform = sample_uniform()
            u = torch.where(mix_mask, u_uniform, u)

        u_min = min(max(float(self.timestep_min), 0.0), 1.0)
        u_max = min(max(float(self.timestep_max), 0.0), 1.0)
        if u_max < u_min:
            u_min, u_max = u_max, u_min
        u = u_min + (u_max - u_min) * u.clamp(0.0, 1.0)

        timesteps = torch.round(u * float(self.num_train_timesteps - 1)).long()
        return timesteps.clamp_(0, int(self.num_train_timesteps) - 1)

    def make_noisy_latent_flow_matching(self, x0, timestep, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sigma = self._sigma_from_timestep(timestep, dtype=x0.dtype, device=x0.device)
        while sigma.ndim < x0.ndim:
            sigma = sigma.view(*sigma.shape, *([1] * (x0.ndim - sigma.ndim)))
        x_t = (1.0 - sigma) * x0 + sigma * noise
        velocity_target = noise - x0
        return x_t, noise, velocity_target

    def predict_velocity(self, x_t, timestep, vace_context, context, context_scale=1.0):
        latent_model_input = [x_t] if isinstance(x_t, torch.Tensor) else x_t
        if timestep.ndim == 0:
            timestep = timestep[None]
        seq_len = self.compute_seq_len(latent_model_input[0].shape)
        arg_c = {"context": context, "seq_len": seq_len}
        return self.model(
            latent_model_input,
            t=timestep,
            vace_context=vace_context,
            vace_context_scale=context_scale,
            **arg_c,
        )[0]

    def velocity_to_x0(self, x_t, timestep, velocity_pred):
        sigma = self._sigma_from_timestep(timestep, dtype=x_t.dtype, device=x_t.device)
        while sigma.ndim < x_t.ndim:
            sigma = sigma.view(*sigma.shape, *([1] * (x_t.ndim - sigma.ndim)))
        return x_t - sigma * velocity_pred

    def training_step(
        self,
        input_frames,
        input_masks,
        target_frames,
        input_ref_images=None,
        context_scale=1.0,
        latent_loss_type="mse_x0",
        compute_latent_loss=True,
        decode_outputs=True,
        detach_latents_in_output=True,
        decode_target_with_no_grad=True,
    ):
        """
        Dense one-step training step.

        If decode_outputs=True, returns:
          video_pred: decoded x0_pred, keeps gradient to x0_pred and DiT-LoRA.
          video_target: decoded x0 target, no grad by default.

        You can ignore the internal latent loss and do your own external image loss:
          out = trainer.training_step(..., compute_latent_loss=False, decode_outputs=True)
          loss = your_loss(out["video_pred"], out["video_target"])
          loss.backward()

        VAE decoder parameters are frozen, but decoding video_pred is still differentiable
        with respect to x0_pred. Therefore gradients flow:
          image loss -> frozen VAE decoder ops -> x0_pred -> DiT/VACE LoRA params.
        """
        if input_ref_images is None:
            input_ref_images = [None] * len(input_frames)

        input_frames = self._to_device_list(input_frames, dtype=torch.float32)
        input_masks = self._to_device_list(input_masks, dtype=torch.float32)
        target_frames = self._to_device_list(target_frames, dtype=torch.float32)

        with torch.no_grad():
            context = self.get_empty_context()
            _, vace_context = self.encode_vace_context(input_frames, input_masks, input_ref_images)
            x0_list = self.encode_target_latent(target_frames, input_ref_images=None)

        if len(x0_list) != 1:
            raise NotImplementedError("This dense one-step helper currently expects list length 1.")

        x0 = x0_list[0].to(self.device, dtype=torch.float32)
        timestep = self.sample_training_timestep(self.device, batch_size=1)
        x_t, noise, velocity_target = self.make_noisy_latent_flow_matching(x0, timestep)

        self.model.train()
        with torch.amp.autocast("cuda", dtype=self.param_dtype, enabled=(self.device.type == "cuda")):
            velocity_pred = self.predict_velocity(
                x_t=x_t,
                timestep=timestep,
                vace_context=vace_context,
                context=context,
                context_scale=context_scale,
            )
            x0_pred = self.velocity_to_x0(x_t, timestep, velocity_pred)

            if compute_latent_loss:
                loss_x0 = F.mse_loss(x0_pred.float(), x0.float())
                loss_v = F.mse_loss(velocity_pred.float(), velocity_target.float())
                if latent_loss_type == "mse_x0":
                    loss = loss_x0
                elif latent_loss_type == "mse_v":
                    loss = loss_v
                elif latent_loss_type == "mse_x0_plus_v":
                    loss = loss_x0 + loss_v
                else:
                    raise ValueError(f"Unsupported latent_loss_type: {latent_loss_type}")
            else:
                loss_x0 = F.mse_loss(x0_pred.float(), x0.float()).detach()
                loss_v = F.mse_loss(velocity_pred.float(), velocity_target.float()).detach()
                loss = None

        out = {
            "loss": loss,
            "loss_x0": loss_x0.detach(),
            "loss_v": loss_v.detach(),
            "timestep": timestep.detach(),
            "x0_pred": x0_pred.detach() if detach_latents_in_output else x0_pred,
            "x0": x0.detach() if detach_latents_in_output else x0,
        }

        if decode_outputs:
            # Keep VAE decoder frozen, but DO NOT use no_grad for video_pred.
            # This is required for external RGB losses to train LoRA.
            was_training = None
            if hasattr(self.vae, "model"):
                was_training = self.vae.model.training
                self.vae.model.eval()

            with torch.amp.autocast("cuda", dtype=self.param_dtype, enabled=(self.device.type == "cuda")):
                video_pred = self.decode_latent([x0_pred], input_ref_images=None)[0]

            if decode_target_with_no_grad:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=self.param_dtype, enabled=(self.device.type == "cuda")):
                        video_target = self.decode_latent([x0.detach()], input_ref_images=None)[0]
            else:
                with torch.amp.autocast("cuda", dtype=self.param_dtype, enabled=(self.device.type == "cuda")):
                    video_target = self.decode_latent([x0], input_ref_images=None)[0]

            if hasattr(self.vae, "model") and was_training is not None:
                self.vae.model.train(was_training)

            out["video_pred"] = video_pred
            out["video_target"] = video_target.detach() if decode_target_with_no_grad else video_target

        return out

    @torch.no_grad()
    def dense_one_step_infer(
        self,
        input_frames,
        input_masks,
        input_ref_images=None,
        context_scale=1.0,
        timestep=None,
        seed=-1,
        decode=True,
    ):
        if input_ref_images is None:
            input_ref_images = [None] * len(input_frames)

        input_frames = self._to_device_list(input_frames, dtype=torch.float32)
        input_masks = self._to_device_list(input_masks, dtype=torch.float32)
        context = self.get_empty_context()
        z0_cond, vace_context = self.encode_vace_context(input_frames, input_masks, input_ref_images)

        target_shape = list(z0_cond[0].shape)
        target_shape[0] = int(target_shape[0] / 2)

        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        x_t = torch.randn(
            target_shape[0], target_shape[1], target_shape[2], target_shape[3],
            dtype=torch.float32,
            device=self.device,
            generator=seed_g,
        )
        if timestep is None:
            timestep = self.one_step_timestep
        if timestep is None:
            timestep = self.num_train_timesteps - 1
        timestep = torch.tensor([int(timestep)], device=self.device, dtype=torch.long)

        self.model.eval()
        with torch.amp.autocast("cuda", dtype=self.param_dtype, enabled=(self.device.type == "cuda")):
            velocity_pred = self.predict_velocity(
                x_t=x_t,
                timestep=timestep,
                vace_context=vace_context,
                context=context,
                context_scale=context_scale,
            )
            x0_pred = self.velocity_to_x0(x_t, timestep, velocity_pred)

        if not decode:
            return x0_pred
        return self.decode_latent([x0_pred], input_ref_images)[0]
