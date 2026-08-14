# CIFAR-10 Image Classification with Transfer Learning and Fine-Tuning

<p align="center">
  <b>PyTorch • Transfer Learning • Fine-Tuning • ResNet18</b>
</p>

<p align="center">
A modular deep learning project that applies a two-stage transfer learning strategy using a pretrained ResNet18 model to classify images from the CIFAR-10 dataset.
</p>

---

## Overview

This project demonstrates how a pretrained convolutional neural network can be adapted to a new image classification problem using **transfer learning** and **selective fine-tuning**.

Rather than training a CNN entirely from scratch, the project uses a **ResNet18 model pretrained on ImageNet**. Training is divided into two stages:

1. **Feature Extraction** — The pretrained ResNet18 backbone is frozen, and only the new classification layer is trained.
2. **Fine-Tuning** — The final ResNet block (`layer4`) is unfrozen and fine-tuned using differential learning rates.

The project follows a modular design and includes training, validation, checkpointing, early stopping, learning-rate scheduling, evaluation, visualization, reproducibility, and an evaluation-only mode.

---

## Key Features

- Pretrained **ResNet18** with ImageNet weights
- Two-stage transfer learning pipeline
- Feature extraction
- Selective fine-tuning of `layer4`
- Differential learning rates
- AdamW optimizer
- Weight decay regularization
- `ReduceLROnPlateau` learning-rate scheduler
- Early stopping
- Best-model checkpointing
- Training and validation monitoring
- Classification report
- Per-class accuracy analysis
- Confusion matrix visualization
- Correct and misclassified prediction visualization
- Reproducible experiments with a fixed seed
- Evaluation-only mode
- Modular project structure

---

# Results

The final fine-tuned ResNet18 model achieved the following performance on the CIFAR-10 test set.

| Metric | Result |
|---|---:|
| **Test Accuracy** | **90.95%** |
| **Test Loss** | **0.2739** |
| **Macro F1-Score** | **90.92%** |
| **Weighted F1-Score** | **90.92%** |

The model achieved strong overall performance, with particularly high accuracy on automobiles, ships, airplanes, horses, and trucks.

---

# Prediction Visualizations

## Correct Predictions

Examples of images correctly classified by the final fine-tuned model.

<p align="center">
  <img src="./images/correct_predictions.png" alt="Correct Predictions" width="900">
</p>

Although CIFAR-10 images are originally only **32 × 32 pixels**, they are resized to **224 × 224** before being passed into ResNet18. Enlarging these low-resolution images for visualization can make them appear blurry. This is expected and does not indicate a problem with the visualization code.

---

## Misclassified Predictions

Examples of challenging images that the model classified incorrectly.

<p align="center">
  <img src="./images/misclassified_predictions.png" alt="Misclassified Predictions" width="900">
</p>

Most classification errors occur between visually similar categories, particularly among animal classes such as cats, dogs, birds, and deer.

These examples are useful for understanding where the model struggles rather than relying only on overall accuracy.

---

# Training Strategy

The project uses a structured two-stage transfer learning approach.

```text
                    CIFAR-10 Dataset
                           │
                           ▼
              Data Augmentation & Preprocessing
                           │
                           ▼
                  Resize to 224 × 224
                           │
                           ▼
                  ImageNet Normalization
                           │
                           ▼
                 Pretrained ResNet18 Model
                           │
                 ┌─────────┴─────────┐
                 │                   │
                 ▼                   ▼
          Stage 1                 Stage 2
     Feature Extraction        Fine-Tuning
                 │                   │
                 └─────────┬─────────┘
                           │
                           ▼
                    Model Evaluation
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
    Classification      Per-Class       Confusion
       Report            Accuracy         Matrix
                           │
                           ▼
                 Prediction Visualization
