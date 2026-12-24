import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

class ComplexImageCubeDataset(Dataset):
    def __init__(self, data, data2, gt, windowSize=5, removeZeroLabels=True):
        self.windowSize = windowSize
        self.margin = (windowSize - 1) // 2
        self.removeZeroLabels = removeZeroLabels

        # 零填充数据
        self.padded_data = np.pad(
            data,
            pad_width=((self.margin, self.margin), (self.margin, self.margin), (0, 0)),
            mode='constant',
            constant_values=0
        )
        
        # 零填充第二个数据源（data2）
        self.padded_data2 = np.pad(
            data2,
            pad_width=((self.margin, self.margin), (self.margin, self.margin), (0, 0)),
            mode='constant',
            constant_values=0
        )

        # 构建坐标-标签列表
        self.label_coords = []
        for r in range(gt.shape[0]):
            for c in range(gt.shape[1]):
                if not removeZeroLabels or gt[r, c] > 0:
                    self.label_coords.append((r, c, gt[r, c]))

        # 标签数组（用于 stratified sampling 等）
        self.labels = np.array([label for _, _, label in self.label_coords])
        if removeZeroLabels:
            self.labels -= 1

    def __len__(self):
        return len(self.label_coords)

    def __getitem__(self, idx):
        r, c, orig_label = self.label_coords[idx]

        pr, pc = r + self.margin, c + self.margin

        # 提取两个 patch
        patch = self.padded_data[
            pr - self.margin: pr + self.margin + 1,
            pc - self.margin: pc + self.margin + 1
        ]
        patch2 = self.padded_data2[
            pr - self.margin: pr + self.margin + 1,
            pc - self.margin: pc + self.margin + 1
        ]

        label = orig_label
        if self.removeZeroLabels:
            label -= 1

        # 转换为 tensor，并调整维度 [H, W, C] -> [C, H, W]
        patch = torch.FloatTensor(patch).permute(2, 0, 1)
        patch2 = torch.FloatTensor(patch2).permute(2, 0, 1)

        return (patch, patch2), torch.tensor(label, dtype=torch.long)

def create_dataloader(dataset, batch_size, shuffle=True):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=8,
        pin_memory=True  # 加速CPU到GPU的数据传输
    )   
    
class ComplexImageCubeDatasetIDX(Dataset):
    def __init__(self, data, data2, gt, windowSize=13, removeZeroLabels=True):
        """
        动态生成图像立方体数据集，同时处理两个数据源，并返回两个 patch + label
        
        参数:
        data: 原始数据1 [H, W, C1]
        data2: 原始数据2 [H, W, C2]
        gt: 标签图 [H, W]
        windowSize: 滑动窗口尺寸 (奇数)
        removeZeroLabels: 是否移除0标签
        """
        self.windowSize = windowSize
        self.margin = (windowSize - 1) // 2
        self.removeZeroLabels = removeZeroLabels
        self.gt=gt
        # 零填充第一个数据源
        self.padded_data = np.pad(
            data,
            pad_width=((self.margin, self.margin), (self.margin, self.margin), (0, 0)),
            mode='constant',
            constant_values=0
        )

        # 零填充第二个数据源
        self.padded_data2 = np.pad(
            data2,
            pad_width=((self.margin, self.margin), (self.margin, self.margin), (0, 0)),
            mode='constant',
            constant_values=0
        )

        # 预计算有效样本的坐标和标签
        self.indices = []
        self.labels = []
        for r in range(gt.shape[0]):
            for c in range(gt.shape[1]):
                label = gt[r, c]
                if removeZeroLabels and label == 0:
                    continue
                self.indices.append((r, c))
                self.labels.append(label)

        # 转换为 numpy 数组用于分层抽样等操作
        self.labels_arr = np.array(self.labels)
        if removeZeroLabels:
            self.labels_arr -= 1

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        r, c = self.indices[idx]
        label = self.gt[r, c]

        pr, pc = r + self.margin, c + self.margin

        # 提取第一个 patch
        patch1 = self.padded_data[
            pr - self.margin : pr + self.margin + 1,
            pc - self.margin : pc + self.margin + 1
        ]

        # 提取第二个 patch
        patch2 = self.padded_data2[
            pr - self.margin : pr + self.margin + 1,
            pc - self.margin : pc + self.margin + 1
        ]

        # 转换为 tensor 并调整维度 [H, W, C] -> [C, H, W]
        patch1_tensor = torch.FloatTensor(patch1).permute(2, 0, 1)
        patch2_tensor = torch.FloatTensor(patch2).permute(2, 0, 1)

        # 处理标签
        if self.removeZeroLabels:
            label -= 1

        label_tensor = torch.tensor(label, dtype=torch.long)

        # 返回两个 patch 和标签
        return (patch1_tensor, patch2_tensor), label_tensor

def Standardize_data(X, eps=1e-8):
    new_X = np.zeros(X.shape, dtype=X.dtype)
    _, _, c = X.shape
    for i in range(c):
        channel = X[:, :, i]
        mean = np.mean(channel)
        std = np.std(channel)
        new_X[:, :, i] = (channel - mean) / (std + eps)  # 加上小量防止除零
        
    return new_X

def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2* margin, X.shape[2]),dtype=('float16'))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX

def createComplexImageCubes(X, y, windowSize=5, removeZeroLabels = True):
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    # split patches
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]), dtype=('float16'))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]   
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r-margin, c-margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels>0,:,:,:]
        patchesLabels = patchesLabels[patchesLabels>0]
        patchesLabels -= 1
    return patchesData, patchesLabels

def createComplexImageCubesMINI(X, y, windowSize=5, removeZeroLabels = True):
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    # split patches
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]), dtype=('float32'))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin,2):
        for c in range(margin, zeroPaddedX.shape[1] - margin,2):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]   
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r-margin, c-margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels>0,:,:,:]
        patchesLabels = patchesLabels[patchesLabels>0]
        patchesLabels -= 1
    return patchesData, patchesLabels

def createComplexImageCubesIDX(X, y, windowSize=5, removeZeroLabels=True):
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    
    gtIndices = np.zeros((X.shape[0] * X.shape[1], 2), dtype=int)
    
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]), dtype='float16')
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r - margin, c - margin]
            
            gtIndices[patchIndex] = [r - margin, c - margin]
            
            patchIndex += 1
    
    if removeZeroLabels:
        valid_indices = patchesLabels > 0
        patchesData = patchesData[valid_indices, :, :, :]
        patchesLabels = patchesLabels[valid_indices]
        patchesLabels -= 1
        gtIndices = gtIndices[valid_indices]
    
    return patchesData, patchesLabels, gtIndices