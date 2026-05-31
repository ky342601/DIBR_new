import torch
import torch.nn as nn


class REBNCONV(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class TimeMerge(nn.Module):
    """
    Merge 2D feature maps on channel dimension: cat(prev, cur) -> 2C, then 2C -> C.
    """

    def __init__(self, channels):
        super().__init__()
        self.merge = nn.Sequential(
            REBNCONV(2 * channels, channels),
            # nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, prev_map, cur_map):
        x = torch.cat([prev_map, cur_map], dim=1)
        return self.merge(x)


class TimeAVG(nn.Module):
    """
    EMA on flattened features and concatenation.
    Input cur_flat: (B, 1, 4D*N)
    Output cat_flat: (B, 1, 2*(4D*N))
    """

    def __init__(self, ema=0.5):
        super().__init__()
        self.ema = ema
        self.prev = None

    @torch.no_grad()
    def reset(self):
        self.prev = None

    def forward(self, cur_flat):
        if self.prev is None or self.prev.shape != cur_flat.shape:
            prev = cur_flat
        else:
            prev = self.prev

        cat_flat = torch.cat([prev, cur_flat], dim=-1)

        self.prev = self.ema * prev + (1.0 - self.ema) * cur_flat
        self.prev = self.prev.detach()

        return cat_flat
