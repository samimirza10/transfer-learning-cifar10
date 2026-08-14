# CIFAR-10 Image Classification using Transfer Learning with PyTorch

A professional deep learning project demonstrating **transfer learning and fine-tuning using a pretrained ResNet18 model** on the CIFAR-10 image classification dataset.

The project follows a two-stage training strategy:

1. **Feature Extraction** — Freeze the pretrained ResNet backbone and train only the new classification layer.
2. **Fine-Tuning** — Unfreeze the final ResNet block and fine-tune it using differential learning rates.

The project is designed with a modular structure and includes training, checkpointing, evaluation, visualization, reproducibility, and an evaluation-only mode.

---

## Project Overview

CIFAR-10 is a benchmark image classification dataset containing 60,000 RGB images across 10 classes.

Instead of training a convolutional neural network completely from scratch, this project uses a **ResNet18 model pretrained on ImageNet**.

The pretrained model already contains useful visual representations learned from millions of images. These learned features are adapted to the CIFAR-10 classification task through transfer learning.

### Workflow

```text
CIFAR-10 Dataset
       │
       ▼
Data Augmentation & Preprocessing
       │
       ▼
Resize Images to 224 × 224
       │
       ▼
ImageNet Normalization
       │
       ▼
Pretrained ResNet18
       │
       ├── Stage 1: Feature Extraction
       │
       └── Stage 2: Fine-Tuning
       │
       ▼
Model Evaluation
       │
       ├── Classification Report
       ├── Per-Class Accuracy
       ├── Confusion Matrix
       └── Prediction Visualizations