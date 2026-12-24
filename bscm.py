# bscm.py
import torch
import torch.nn as nn

class BSCM(nn.Module):
    """
    BSCM - 来自 CVPR 2020
    针对小尺寸高阶特征图，显式提取水平和垂直方向的长条状核心纹理，防止细节丢失
    """
    def __init__(self, in_channels, pool_size=None):
        super().__init__()
        # 使用自适应平均池化，独立压缩宽度和高度
        self.pool1 = nn.AdaptiveAvgPool2d((None, 1))  # 留住高度，压缩宽度为1 -> 提取垂直特征
        self.pool2 = nn.AdaptiveAvgPool2d((1, None))  # 留住宽度，压缩高度为1 -> 提取水平特征
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        _, _, h, w = x.size()
        # 沿两个方向特征广播（Expand）回原图尺寸并相加
        x1 = self.pool1(x).expand(-1, -1, h, w)
        x2 = self.pool2(x).expand(-1, -1, h, w)
        out = self.conv(x1 + x2)
        return x + out  # 残差连接


# 💡 独立的模块测试脚本，确保顶格编写
if __name__ == '__main__':
    print("正在单独测试 BSCM 模块...")
    
    # 模拟输入数据 [Batch, Channel, Height, Width]
    x = torch.randn(32, 128, 13, 13)
    
    # 实例化并前向传播
    bscm_module = BSCM(in_channels=128)
    out = bscm_module(x)
    
    print("输入尺寸:", x.shape)
    print("输出尺寸:", out.shape)
    if x.shape == out.shape:
        print("✅ BSCM 模块测试成功！输入与输出维度完全一致。\n")