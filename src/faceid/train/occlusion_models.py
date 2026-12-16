"""Variantes del MobileFaceNet de InsightFace c6c3af7, antes de conv_sep/GDC."""
import torch
from torch import nn
from torch.nn import functional as F


class MaskDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.start = nn.Conv2d(channels[-1], 16, 1)
        self.fuse = nn.ModuleList(nn.Sequential(nn.Conv2d(c + 16, 16, 1),
                                                nn.BatchNorm2d(16), nn.PReLU(16),
                                                nn.Conv2d(16, 16, 3, padding=1, groups=16))
                                  for c in reversed(channels[:-1]))
        self.logits = nn.Conv2d(16, 1, 1)

    def forward(self, maps):
        x = self.start(maps[-1])
        for fuse, skip in zip(self.fuse, reversed(maps[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = fuse(torch.cat((x, skip), dim=1))
        return F.interpolate(self.logits(x), scale_factor=2, mode="bilinear", align_corners=False)


class OcclusionMBF(nn.Module):
    def __init__(self, base, variant):
        super().__init__()
        self.base, self.variant = base, variant
        channels = [c * base.scale for c in (64, 64, 128, 128)]
        width = channels[-1]
        if variant == "attention":
            self.position = nn.Parameter(torch.empty(1, 49, width))
            nn.init.normal_(self.position, std=.02)
            self.attention = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.,
                                                         activation="gelu", batch_first=True, norm_first=True)
        else:
            self.decoder = MaskDecoder(channels)

    def features_and_mask(self, x, auxiliary):
        maps = []
        for i, layer in enumerate(self.base.layers):
            x = layer(x)
            if i in (1, 3, 5, 7):
                maps.append(x)
        logits = None
        if self.variant == "attention":
            tokens = x.flatten(2).transpose(1, 2)
            x = self.attention(tokens + self.position.to(x.dtype)).transpose(1, 2).reshape_as(x)
        elif auxiliary or self.variant == "gated":
            logits = self.decoder(maps)
            if self.variant == "gated":
                gate = F.adaptive_avg_pool2d(logits.float().sigmoid(), x.shape[-2:])
                x = x * (1 - gate.to(x.dtype))
        return self.base.features(self.base.conv_sep(x.float())), logits

    def forward(self, x):
        return self.features_and_mask(x, auxiliary=False)[0]
