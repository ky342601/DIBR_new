import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov2 import DINOv2
from .dpt import DPTHead
from .time_merge import TimeMerge, TimeAVG


class DepthAnythingV2_Time(nn.Module):
    def __init__(
        self,
        encoder="vits",
        features=64,
        out_channels=[48, 96, 192, 384],
        use_clstoken=False,
    ):
        super().__init__()

        self.intermediate_layer_idx = {
            "vits": [2, 5, 8, 11],
            "vitb": [2, 5, 8, 11],
            "vitl": [4, 11, 17, 23],
            "vitg": [9, 19, 29, 39],
        }

        self.encoder_name = encoder
        self.pretrained = DINOv2(model_name=encoder)
        self.depth_head = DPTHead(
            in_channels=self.pretrained.embed_dim,
            features=features,
            use_bn=False,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
        )

        self.time_avg = TimeAVG(ema=0.5)
        self.time_merge = nn.ModuleList([TimeMerge(c) for c in out_channels])

        # frozen encoder
        for param in self.pretrained.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def reset_temporal(self):
        self.time_avg.reset()

    def _encode_tokens(self, x_bt):
        # x_bt: (BT, 3, H, W)
        return self.pretrained.get_intermediate_layers(
            x_bt,
            self.intermediate_layer_idx[self.encoder_name],
            return_class_token=True,
        )

    def _pack_4level_tokens(self, feats):
        # feats: tuple/list of 4 elements, each (tokens, cls)
        token_list = [x[0] for x in feats]  # each (BT, N, D)
        token_tensor = torch.stack(token_list, dim=1)  # (BT, 4, N, D)

        bsz_t, _, n_tokens, dims = token_tensor.shape
        packed = token_tensor.permute(0, 1, 3, 2).reshape(bsz_t, 1, 4 * dims, n_tokens)  # (BT,1,4D,N)
        return packed, n_tokens, dims

    @staticmethod
    def _unpack_to_4level_tokens(x_flat, n_tokens, dims):
        # x_flat: (BT, 4*D*N)
        return x_flat.view(x_flat.shape[0], 4, dims, n_tokens).permute(0, 1, 3, 2).contiguous()

    def encode_video_tokens(self, x_bt):
        """
        x_bt: (BT, 3, H, W)
        returns:
          packed: (BT,1,4D,N)
          patch_h, patch_w
          n_tokens, dims
        """
        patch_h, patch_w = x_bt.shape[-2] // 14, x_bt.shape[-1] // 14
        feats = self._encode_tokens(x_bt)
        packed, n_tokens, dims = self._pack_4level_tokens(feats)
        return packed, patch_h, patch_w, n_tokens, dims

    def decode_from_catflat(self, cat_flat_bt, patch_h, patch_w, n_tokens, dims, orig_h=None, orig_w=None):
        """
        cat_flat_bt: (BT, 1, 2*(4*D*N))
        """
        feature_size = 4 * dims * n_tokens

        pre_flat = cat_flat_bt[:, :, :feature_size].reshape(cat_flat_bt.shape[0], feature_size)
        cur_flat = cat_flat_bt[:, :, feature_size:].reshape(cat_flat_bt.shape[0], feature_size)

        pre_tokens = self._unpack_to_4level_tokens(pre_flat, n_tokens, dims)  # (BT,4,N,D)
        cur_tokens = self._unpack_to_4level_tokens(cur_flat, n_tokens, dims)  # (BT,4,N,D)

        pre_maps = self.depth_head.forward_outfeature(pre_tokens, patch_h, patch_w)
        cur_maps = self.depth_head.forward_outfeature(cur_tokens, patch_h, patch_w)

        fused_maps = [
            self.time_merge[i](pre_maps[i], cur_maps[i]) for i in range(4)
        ]

        return self.depth_head.forward_decode_from_maps(fused_maps, patch_h, patch_w, orig_h, orig_w)

    def forward(self, x, dsample_h:int, dsample_w:int, reset_temporal=False, pair_cut_mask=None):
        """
        x:
          clip mode  -> (B,T,3,H,W)
          frame mode -> (B,3,H,W)
        pair_cut_mask:
          clip mode only, optional (B,T-1) bool/float mask.
          1/True means shot boundary between t-1 and t, temporal history is reset at t.
        returns:
          clip mode  -> (B,T,1,H,W)
          frame mode -> (B,1,H,W)
        """
        input_was_frame = x.dim() == 4
        if input_was_frame:
            x = x.unsqueeze(1)

        if reset_temporal:
            self.reset_temporal()

        bsz, clip_len, chn, orig_h, orig_w = x.shape

        bt = bsz * clip_len
        x_bt = x.reshape(bt, chn, orig_h, orig_w)
        x_bt = F.interpolate(x_bt, (dsample_h, dsample_w), mode="bilinear", align_corners=True)

        if (not input_was_frame) and (pair_cut_mask is not None):
            if pair_cut_mask.shape != (bsz, max(clip_len - 1, 0)):
                raise ValueError(
                    f"pair_cut_mask shape mismatch, expected {(bsz, max(clip_len - 1, 0))}, got {tuple(pair_cut_mask.shape)}"
                )
            pair_cut_mask = pair_cut_mask.to(device=x.device).bool()

        packed, patch_h, patch_w, n_tokens, dims = self.encode_video_tokens(x_bt)

        # (BT,1,4D,N) -> (B,T,1,4D*N)
        _, _, four_d, _ = packed.shape
        cur_flat = packed.reshape(bsz, clip_len, 1, four_d * n_tokens)

        cat_list = []

        if input_was_frame:
            # streaming mode: persistent history
            for t in range(clip_len):
                cat_t = self.time_avg(cur_flat[:, t])
                cat_list.append(cat_t)
        else:
            # clip mode: local history per call (no cross-batch leakage)
            prev_t = None
            for t in range(clip_len):
                cur_t = cur_flat[:, t]
                if prev_t is None:
                    prev_t = cur_t

                # On shot boundary, reset temporal state by replacing previous with current.
                if pair_cut_mask is not None and t > 0:
                    cut_t = pair_cut_mask[:, t - 1].view(bsz, 1, 1)
                    prev_for_cat = torch.where(cut_t, cur_t, prev_t)
                else:
                    prev_for_cat = prev_t

                cat_t = torch.cat([prev_for_cat, cur_t], dim=-1)
                cat_list.append(cat_t)
                prev_t = 0.5 * prev_for_cat + 0.5 * cur_t

        cat_all = torch.stack(cat_list, dim=1)   # (B,T,1,2*(4D*N))
        cat_bt = cat_all.reshape(bt, 1, -1)      # (BT,1,2*(4D*N))

        depth = self.decode_from_catflat(cat_bt, patch_h, patch_w, n_tokens, dims, orig_h, orig_w)
        depth = F.relu(depth).reshape(bsz, clip_len, 1, orig_h, orig_w)

        if input_was_frame:
            return depth[:, 0]
        return depth
