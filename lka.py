import torch
import torch.nn as nn

class LKA(nn.Module):
    """
    Large Kernel Attention (LKA) 
    来自论文: Visual Attention Network (VAN)
    """
    def __init__(self, dim):
        super().__init__()
        # 1. 局部特征捕捉 (5x5 深度卷积)
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        
        # 2. 长程上下文捕捉 (7x7 空洞深度卷积，扩张率为 3)
        # 它的实际感受野相当于 21x21，但参数量极小
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, dilation=3, groups=dim)
        
        # 3. 通道间特征融合 (1x1 卷积)
        self.conv1 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x.clone()        
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)
        return u * attn  # 注意力机制：用计算出的权重去乘以原始特征


# 💡 注意：下面的 if 必须顶格写，代表它是独立于 LKA 类的测试脚本
if __name__ == '__main__':
    # 这一块作为 if 的子代码，全部统一缩进 4 个空格
    print("正在测试 LKA 模块...")
    
    # 模拟一个 batch_size=32, 通道数=128, 图像大小=13x13 的特征图
    x = torch.randn(32, 128, 13, 13)
    
    # 实例化模块
    lka_module = LKA(dim=128)
    
    # 前向传播
    out = lka_module(x)
    
    print("输入尺寸:", x.shape)
    print("输出尺寸:", out.shape)
    
    if x.shape == out.shape:
        print("✅ 测试成功！输入与输出维度完全一致，特征动态加权完成。")