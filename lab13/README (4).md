# Lab 13: Vision Transformer (ViT) vs. CNN

**Registration No:** FA23-BAI-037 (d1 = 3, d2 = 7)
**Random seed:** (3 × 10) + 7 = 37
**Device:** CUDA (Colab GPU)

## Setup

- Dataset: CIFAR-10 subset, 4 classes (Airplane, Automobile, Bird, Cat)
- Train: 2,000 images (500 per class) | Test: 500 images (125 per class)
- Model A: CNN, 3 x (Conv2D -> ReLU -> MaxPool) + linear head
- Model B: Mini-ViT, 4x4 patches (64 patches), D = 32, 2 encoder blocks, 2 heads
- Training: 10 epochs, Adam, lr = 1e-3, batch size 64
- Corrupted test set: each test image split into a 4x4 grid (16 blocks) and the blocks randomly permuted

## Training Loss

| Epoch | CNN | Mini-ViT |
|---|---|---|
| 1 | 1.2226 | 1.2250 |
| 2 | 0.8638 | 1.1097 |
| 3 | 0.6995 | 1.0307 |
| 4 | 0.6560 | 0.9480 |
| 5 | 0.5963 | 0.9090 |
| 6 | 0.5500 | 0.8694 |
| 7 | 0.4919 | 0.8308 |
| 8 | 0.4413 | 0.8138 |
| 9 | 0.4116 | 0.7955 |
| 10 | 0.3743 | 0.7729 |

## Results

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 20,964 |
| Training Time (10 Epochs) | 4.0 s | 2.6 s |
| Accuracy on Original Test Set (%) | 74.80 | 62.80 |
| Accuracy on Patch-Shuffled Test Set (%) | 49.20 | 63.00 |
| Accuracy Drop (Δ%) | 25.60 | -0.20 |
