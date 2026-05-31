import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from glob import glob
import random
import cv2
from collections import OrderedDict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from decord import VideoReader, cpu


class OpenVidVideoDataset(Dataset):
    def __init__(self, 
                 data_root,       
                 input_size=518,
                 clip_length=2,
                 subtitle_metadata_path=None,
                 subtitle_prob=0.4,
                 clean_only=False,
                 subtitle_font_path=None,
                 subtitle_stroke_width=2,
                 subtitle_position_jitter=0,
                 logo_dir=None,
                 logo_prob=0.4,
                 logo_min_width_ratio=0.04,
                 logo_max_width_ratio=0.10,
                 logo_max_height_ratio=0.10,
                 logo_margin_ratio=0.03,
                 reader_cache_size=8):
        
        self.data_root = data_root
        self.clip_length = clip_length
        self.input_size = input_size
        self.subtitle_prob = max(0.0, min(1.0, float(subtitle_prob)))
        self.clean_only = clean_only
        self.subtitle_font_path = subtitle_font_path
        self.subtitle_stroke_width = subtitle_stroke_width
        self.subtitle_position_jitter = subtitle_position_jitter

        self.logo_prob = max(0.0, min(1.0, float(logo_prob)))
        self.logo_min_width_ratio = max(0.0, float(logo_min_width_ratio))
        self.logo_max_width_ratio = max(self.logo_min_width_ratio, float(logo_max_width_ratio))
        self.logo_max_height_ratio = max(0.0, float(logo_max_height_ratio))
        self.logo_margin_ratio = max(0.0, float(logo_margin_ratio))

        self.reader_cache_size = max(0, int(reader_cache_size))
        self.subtitle_bank = []
        self.logo_bank = []
        self.clean_video_names = set()
        self._font_cache = {}
        self._reader_cache = OrderedDict()
        self._video_meta = {}
        self._load_subtitle_metadata(subtitle_metadata_path)
        self._load_logo_bank(logo_dir)

        self.video_paths = sorted(glob(os.path.join(data_root, "**/*.mp4"), recursive=True))
        if self.clean_only:
            if not self.clean_video_names:
                raise ValueError("clean_only=True requires subtitle metadata with videos labeled as wotext")
            self.video_paths = [
                path for path in self.video_paths
                if os.path.basename(path) in self.clean_video_names
                or os.path.splitext(os.path.basename(path))[0] in self.clean_video_names
            ]
        
        if len(self.video_paths) == 0:
            raise ValueError(f"No .mp4 files found in {data_root}")

        print(f"Dataset Loaded: Found {len(self.video_paths)} MP4 videos.")

    def __len__(self):
        return len(self.video_paths)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_reader_cache"] = OrderedDict()
        state["_video_meta"] = {}
        return state

    def _load_subtitle_metadata(self, subtitle_metadata_path):
        if not subtitle_metadata_path:
            return

        subtitle_metadata_path = os.path.expanduser(subtitle_metadata_path)
        with open(subtitle_metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        for video_info in metadata:
            video_name = video_info.get("video")
            if not video_name:
                continue
            video_stem = os.path.splitext(video_name)[0]
            if video_info.get("label") == "wotext":
                self.clean_video_names.update({video_name, video_stem})

            for record in video_info.get("records", []):
                for subtitle in record.get("subtitles", []):
                    text = subtitle.get("text", "").strip()
                    if text:
                        self.subtitle_bank.append(subtitle)

        print(
            f"Loaded {len(self.subtitle_bank)} subtitle samples and "
            f"{len(self.clean_video_names) // 2} clean videos from {subtitle_metadata_path}."
        )

    def _load_logo_bank(self, logo_dir):
        if not logo_dir:
            return

        logo_dir = Path(os.path.expanduser(logo_dir))
        if not logo_dir.exists():
            raise ValueError(f"logo_dir does not exist: {logo_dir}")

        exts = {".png", ".webp", ".jpg", ".jpeg", ".bmp"}
        self.logo_bank = [
            str(p) for p in sorted(logo_dir.rglob("*"))
            if p.suffix.lower() in exts
        ]

        if self.logo_prob > 0 and not self.logo_bank:
            raise ValueError(f"No logo images found in logo_dir: {logo_dir}")

        print(f"Loaded {len(self.logo_bank)} logo assets from {logo_dir}.")

    def _get_subtitle_font(self, font_size):
        font_size = max(12, min(96, int(round(font_size))))
        cache_key = (self.subtitle_font_path, font_size)
        if cache_key in self._font_cache:
            return self._font_cache[cache_key]

        font_paths = [self.subtitle_font_path] if self.subtitle_font_path else []
        font_paths += [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for font_path in font_paths:
            if font_path and os.path.exists(font_path):
                self._font_cache[cache_key] = ImageFont.truetype(font_path, font_size)
                return self._font_cache[cache_key]

        self._font_cache[cache_key] = ImageFont.load_default()
        return self._font_cache[cache_key]

    def _render_subtitle_layer(self, height, width):
        subtitle = random.choice(self.subtitle_bank)
        text = subtitle.get("text", "").strip()
        font = self._get_subtitle_font(subtitle.get("font_size_px", 42))
        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)

        jitter = max(0, int(self.subtitle_position_jitter))
        dx = random.randint(-jitter, jitter) if jitter else 0
        dy = random.randint(-jitter, jitter) if jitter else 0
        lines = text.split("\n")
        line_positions = subtitle.get("line_start_positions", [])
        if len(lines) == len(line_positions):
            for line, position in zip(lines, line_positions):
                x = max(0, min(width - 1, int(position.get("x", 0)) + dx))
                y = max(0, min(height - 1, int(position.get("y", 0)) + dy))
                draw.text(
                    (x, y),
                    line,
                    font=font,
                    fill=(255, 255, 255, 255),
                    stroke_width=self.subtitle_stroke_width,
                    stroke_fill=(0, 0, 0, 220),
                )
        else:
            start_position = subtitle.get("start_position", {})
            x = max(0, min(width - 1, int(start_position.get("x", 0)) + dx))
            y = max(0, min(height - 1, int(start_position.get("y", 0)) + dy))
            draw.multiline_text(
                (x, y),
                text,
                font=font,
                fill=(255, 255, 255, 255),
                stroke_width=self.subtitle_stroke_width,
                stroke_fill=(0, 0, 0, 220),
                spacing=4,
            )

        rgba = np.asarray(canvas).astype(np.float32)
        alpha = rgba[..., 3] / 255.0
        text_rgb = rgba[..., :3]
        text_mask = (alpha > 0.01).astype(np.float32)
        return text_rgb, alpha, text_mask

    def _render_logo_layer(self, height, width):
        logo_path = random.choice(self.logo_bank)
        logo = Image.open(logo_path).convert("RGBA")

        # 如果 logo 自带透明边，先裁掉透明 padding，避免尺寸控制失真
        alpha_bbox = logo.getchannel("A").getbbox()
        if alpha_bbox is not None:
            logo = logo.crop(alpha_bbox)

        logo_w, logo_h = logo.size
        if logo_w <= 0 or logo_h <= 0:
            return (
                np.zeros((height, width, 3), dtype=np.float32),
                np.zeros((height, width), dtype=np.float32),
                np.zeros((height, width), dtype=np.float32),
            )

        # 控制 logo 宽度，不要喧宾夺主
        target_w = int(round(width * random.uniform(
            self.logo_min_width_ratio,
            self.logo_max_width_ratio
        )))
        target_w = max(8, min(width, target_w))
        target_h = max(1, int(round(logo_h * (target_w / max(1, logo_w)))))

        # 再限制最大高度
        max_h = max(1, int(round(height * self.logo_max_height_ratio))) \
            if self.logo_max_height_ratio > 0 else height

        if target_h > max_h:
            scale = max_h / max(1, target_h)
            target_h = max_h
            target_w = max(8, int(round(target_w * scale)))

        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        logo = logo.resize((target_w, target_h), resample)
        logo_rgba = np.asarray(logo).astype(np.float32)

        # 不做随机透明度：可见 logo 像素直接不透明贴上
        logo_rgb = logo_rgba[..., :3]
        logo_alpha = (logo_rgba[..., 3] > 0).astype(np.float32)

        # 默认只贴四角，符合水印/台标分布
        # 加权随机位置：
        # 1. logo 与画面边缘的最短距离至少为 32 像素
        # 2. 四角及边缘区域权重大
        # 3. 中心区域权重小，但仍有概率被选中
        margin = 32

        max_x = width - target_w - margin
        max_y = height - target_h - margin
        min_x = margin
        min_y = margin

        # 极端情况下 logo 太大，退化到合法范围内
        if max_x < min_x:
            min_x = 0
            max_x = max(0, width - target_w)

        if max_y < min_y:
            min_y = 0
            max_y = max(0, height - target_h)

        def sample_weighted_position(min_v, max_v):
            """
            在 [min_v, max_v] 内采样。
            beta 分布 alpha < 1 时更偏向两端，因此更容易靠近边缘。
            """
            if max_v <= min_v:
                return min_v

            alpha = 0.45  # 越小越偏向两端；0.4~0.7 都可以
            t = np.random.beta(alpha, alpha)
            return int(round(min_v + t * (max_v - min_v)))

        x = sample_weighted_position(min_x, max_x)
        y = sample_weighted_position(min_y, max_y)

        x = max(0, min(width - target_w, x))
        y = max(0, min(height - target_h, y))

        canvas_rgb = np.zeros((height, width, 3), dtype=np.float32)
        canvas_alpha = np.zeros((height, width), dtype=np.float32)

        canvas_rgb[y:y + target_h, x:x + target_w] = logo_rgb
        canvas_alpha[y:y + target_h, x:x + target_w] = logo_alpha

        logo_mask = (canvas_alpha > 0.01).astype(np.float32)
        return canvas_rgb, canvas_alpha, logo_mask
    
    def _get_video_reader(self, vid_path):
        if self.reader_cache_size <= 0:
            return VideoReader(vid_path, ctx=cpu(0))
        vr = self._reader_cache.get(vid_path)
        if vr is not None:
            self._reader_cache.move_to_end(vid_path)
            return vr
        vr = VideoReader(vid_path, ctx=cpu(0))
        self._reader_cache[vid_path] = vr
        while len(self._reader_cache) > self.reader_cache_size:
            self._reader_cache.popitem(last=False)
        return vr

    def __getitem__(self, idx):
        last_error = None
        for _ in range(8):
            vid_path = self.video_paths[idx % len(self.video_paths)]
            try:
                vr = self._get_video_reader(vid_path)
                if vid_path not in self._video_meta:
                    frame_count = len(vr)
                    height, width, _ = vr[0].shape
                    self._video_meta[vid_path] = (frame_count, height, width)
                total_frames, height, width = self._video_meta[vid_path]
                if total_frames < self.clip_length:
                    raise ValueError(f"video has {total_frames} frames, needs {self.clip_length}")
                if width != 1920 or height != 1080:
                    raise ValueError(f"expected 1920x1080 video, got {width}x{height}")
                start_idx = random.randint(0, total_frames - self.clip_length)
                frame_indices = list(range(start_idx, start_idx + self.clip_length))
                frames = vr.get_batch(frame_indices).asnumpy()
                break
            except Exception as e:
                last_error = e
                self._reader_cache.pop(vid_path, None)
                self._video_meta.pop(vid_path, None)
                idx = random.randrange(len(self.video_paths))
        else:
            raise RuntimeError(f"Failed to load a valid random clip after retries. Last error: {last_error}")

        try:
            height, width = frames[0].shape[:2]
            video_name = os.path.basename(vid_path)
            video_stem = os.path.splitext(video_name)[0]
            can_add_subtitle = (
                bool(self.subtitle_bank)
                and random.random() < self.subtitle_prob
                and (
                    not self.clean_video_names
                    or video_name in self.clean_video_names
                    or video_stem in self.clean_video_names
                )
            )
            can_add_logo = bool(self.logo_bank) and random.random() < self.logo_prob
            if can_add_subtitle:
                text_rgb, alpha, text_mask_raw = self._render_subtitle_layer(height, width)
                alpha = alpha[..., None]
            else:
                text_rgb = alpha = None
                text_mask_raw = np.zeros((height, width), dtype=np.float32)
            if can_add_logo:
                logo_rgb, logo_alpha, logo_mask_raw = self._render_logo_layer(height, width)
                logo_alpha = logo_alpha[..., None]
            else:
                logo_rgb = logo_alpha = None
                logo_mask_raw = np.zeros((height, width), dtype=np.float32)

            text_mask_small = cv2.resize(
                text_mask_raw,
                (self.input_size, self.input_size),
                interpolation=cv2.INTER_NEAREST,
            )
            text_mask_small = torch.from_numpy((text_mask_small > 0.5).astype(np.uint8))
            logo_mask_small = cv2.resize(
                logo_mask_raw,
                (self.input_size, self.input_size),
                interpolation=cv2.INTER_NEAREST,
            )
            logo_mask_small = torch.from_numpy((logo_mask_small > 0.5).astype(np.uint8))
            
            rgb, text_masks, logo_masks = [], [], []
            for frame in frames:
                img_np = frame.astype(np.float32)

                if can_add_subtitle:
                    img_np = img_np * (1.0 - alpha) + text_rgb * alpha

                if can_add_logo:
                    img_np = img_np * (1.0 - logo_alpha) + logo_rgb * logo_alpha

                img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                img_small = cv2.resize(img_np, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC)

                rgb.append(torch.from_numpy(np.ascontiguousarray(img_small)).permute(2, 0, 1))
                text_masks.append(text_mask_small)
                logo_masks.append(logo_mask_small)
                

            return {
                'rgb': torch.stack(rgb, dim=0),
                'textmask': torch.stack(text_masks, dim=0),
                'logomask': torch.stack(logo_masks, dim=0),
                'has_synth_subtitle': torch.tensor(float(can_add_subtitle), dtype=torch.float32),
                'has_synth_logo': torch.tensor(float(can_add_logo), dtype=torch.float32),
            }
        except Exception as e:
            import traceback
            print(f"Worker Error at index {idx}: {e}")
            traceback.print_exc()
            raise e
