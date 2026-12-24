import torch
import torch.nn as nn


# ==========================================
# Channel Attention
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()

        hidden = max(dim // reduction, 8)

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, dim, 1, bias=False)
        )

    def forward(self, x):
        return self.fc(self.avgpool(x))


# ==========================================
# Spatial Attention
# ==========================================
class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=7,
            padding=3,
            bias=False
        )

    def forward(self, x):

        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.max(x, dim=1, keepdim=True)[0]

        x = torch.cat([avg, mx], dim=1)

        return self.conv(x)


# ==========================================
# Official-style Pixel Attention
# ==========================================
class PixelAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.dwconv = nn.Conv2d(
            dim * 2,
            dim,
            kernel_size=7,
            padding=3,
            groups=dim,
            bias=True
        )

    def forward(self, feat, att):

        x = torch.cat([feat, att], dim=1)

        return self.dwconv(x)


# ==========================================
# Enhanced AHFM
# ==========================================
class AHFM(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.ca = ChannelAttention(dim)
        self.sa = SpatialAttention()
        self.pa = PixelAttention(dim)

        self.sigmoid = nn.Sigmoid()

        self.out_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2):

        # encoder + decoder
        feat = x1 + x2

        ca = self.ca(feat)
        sa = self.sa(feat)

        att = ca + sa

        weight = self.sigmoid(
            self.pa(feat, att.expand_as(feat))
        )

        out = (
            feat
            + weight * x1
            + (1 - weight) * x2
        )

        out = self.out_conv(out)

        return out