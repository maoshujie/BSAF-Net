# BSAF-Net: Bidirectional Strip Adaptive Fusion Network for Multimodal Remote Sensing Image Classification

## Abstract

Multimodal remote sensing data provide complementary information for fine-grained land-cover classification in complex scenes. However, global self-attention in Transformers incurs quadratic computational complexity with sequence length, increasing the cost of modeling long-range spatial dependencies. Although different branches extract complementary features, existing fusion methods often fail to fully exploit their distinct responses, limiting the effective integration of discriminative information. Moreover, insufficient directional context modeling hinders the representation of elongated land-cover structures and spatial continuity. To address these challenges, we propose a Bidirectional Strip Adaptive Fusion Network (BSAF-Net). It combines Mamba with a dual-branch Transformer, leveraging Mamba’s linear-complexity sequence modeling to capture long-range dependencies and the Transformer branches to extract global context using different spatial arrangements. An Adaptive Hierarchical Fusion Module (AHFM) jointly models channel-, spatial-, and pixel-level responses and adaptively weights branch features to reinforce complementary information while suppressing redundancy. A Bidirectional Strip Context Module (BSCM) integrates a multiscale encoder–decoder architecture with large-kernel attention to aggregate long-range spatial context along horizontal and vertical directions and fuse bidirectional structural responses, enhancing directional structure representation and spatial continuity. On the MUUFL, Houston 2013, and Augsburg datasets, BSAF-Net achieves overall accuracies of 96.49%, 99.94%, and 97.49%, respectively, outperforming the selected comparison methods. Ablation studies demonstrate the effectiveness and complementarity of AHFM and BSCM in improving overall accuracy and average class-wise accuracy.

## Overview

This repository contains the PyTorch implementation of BSAF-Net for multimodal remote sensing image classification. BSAF-Net combines efficient long-range sequence modeling, complementary global context extraction, adaptive feature fusion, and directional spatial context modeling for the joint classification of hyperspectral imagery (HSI) and complementary LiDAR or SAR data.

The main components are:

- **Bidirectional Mamba and dual-branch Transformer:** capture long-range dependencies and complementary global spatial context using different spatial arrangements.
- **Adaptive Hierarchical Fusion Module (AHFM):** jointly models channel-, spatial-, and pixel-level responses and adaptively integrates complementary branch features while suppressing redundancy.
- **Bidirectional Strip Context Module (BSCM):** combines a multiscale encoder–decoder architecture with large-kernel attention to aggregate horizontal and vertical spatial context and enhance directional structural representations.
- **Classification head:** aggregates the refined features to predict the land-cover category of the center pixel.

## Reported Results

The paper reports the following overall accuracy (OA):

| Dataset | Modalities | OA |
| --- | --- | ---: |
| MUUFL | HSI + LiDAR | 96.49% |
| Houston 2013 | HSI + LiDAR | 99.94% |
| Augsburg | HSI + SAR | 97.49% |

## Repository Structure

```text
BSAF-Net/
|-- Datasets/
|   `-- MUUFL/
|       |-- HSI.mat
|       |-- LiDAR.mat
|       `-- muufl_gt.mat
|-- main.py         # Training and evaluation entry point
|-- model.py        # BSAF-Net implementation
|-- ahfm.py         # Adaptive hierarchical fusion module
|-- bscm.py         # Bidirectional strip context module
|-- lka.py          # Large-kernel attention
|-- bimamba.py      # Bidirectional Mamba implementation
|-- pscan.py        # Parallel selective scan
|-- load_data.py    # Dataset loading utilities
|-- utils.py        # Preprocessing and PyTorch datasets
`-- README.md
```

The MUUFL dataset is included in this repository. Reproducing the Houston 2013 and Augsburg experiments requires the corresponding datasets and model configurations.

## Requirements

- Python 3.10 (recommended)
- PyTorch
- NumPy
- SciPy
- scikit-learn
- tqdm
- Matplotlib

Install PyTorch according to your CUDA environment using the [official instructions](https://pytorch.org/get-started/locally/), and install the remaining packages with:

```bash
pip install numpy scipy scikit-learn tqdm matplotlib
```

A CUDA-capable GPU is recommended for training. The optional `mamba-ssm` CUDA backend can accelerate Mamba operations; a PyTorch fallback is included.

## Training

From the `BSAF-Net` directory, run:

```bash
python main.py --learning_rate 1e-3 --train_bs 32
```

Model evaluation is integrated into the training process. The best-performing model checkpoint is saved to `/tmp/output/model.pth`.

## Citation

If this work is useful in your research, please cite the paper:

> BSAF-Net: Bidirectional Strip Adaptive Fusion Network for Multimodal Remote Sensing Image Classification.