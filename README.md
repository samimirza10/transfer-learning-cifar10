# CIFAR-10 Image Classification with Transfer Learning and Fine-Tuning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Transfer%20Learning-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

**PyTorch • Transfer Learning • Fine-Tuning • ResNet18**

A modular deep learning project that applies transfer learning and selective fine-tuning using a pretrained ResNet18 model to classify images from the CIFAR-10 dataset.

<p align="center">
  <img src="images/confusion_matrix.png" alt="CIFAR-10 Confusion Matrix" width="600">
</p>

---

## Overview

This project demonstrates a practical **two-stage transfer learning workflow** for image classification using **PyTorch** and a pretrained **ResNet18** model.

Instead of training a convolutional neural network from scratch, the model leverages representations learned through **ImageNet pretraining** and adapts them to the CIFAR-10 classification task through two stages:

1. **Feature Extraction** — The pretrained backbone is frozen, and only the final classification layer is trained.
2. **Selective Fine-Tuning** — The final ResNet block (`layer4`) is unfrozen and trained alongside the classifier using differential learning rates.

The project follows a modular architecture and includes training, validation, checkpointing, evaluation, classification metrics, prediction visualizations, and an evaluation-only mode.

---

## Quick Start

```bash
git clone https://github.com/samimirza10/transfer-learning-cifar10.git
cd transfer-learning-cifar10
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

By default this runs the full training pipeline (Stage 1 → Stage 2 → evaluation). See [Evaluation-Only Mode](#evaluation-only-mode) to skip training and evaluate a saved checkpoint instead.

---

## Key Features

- Pretrained **ResNet18** initialized with ImageNet weights
- Two-stage transfer learning pipeline
- Feature extraction with a frozen backbone
- Selective fine-tuning of `layer4`
- Freezing and unfreezing of model layers
- Differential learning rates for backbone and classifier
- AdamW optimizer with weight decay
- `ReduceLROnPlateau` learning-rate scheduling
- Early stopping
- Best-model checkpointing
- Training and validation monitoring
- Classification report generation
- Per-class accuracy analysis
- Confusion matrix visualization
- Correct prediction visualization
- Misclassified prediction visualization
- Reproducible experiments with a fixed random seed
- Modular project architecture
- Evaluation-only mode

---

## Results

The final fine-tuned ResNet18 model achieved the following results on the CIFAR-10 test set:

| Metric                | Result     |
| ---------------------- | ---------- |
| **Test Accuracy**      | **90.95%** |
| **Test Loss**          | **0.2739** |
| **Macro F1-Score**     | **90.92%** |
| **Weighted F1-Score**  | **90.92%** |

The final model achieved strong and balanced performance across the CIFAR-10 classes, demonstrating the effectiveness of combining pretrained representations with selective fine-tuning.

---

## Prediction Visualizations

### Correct Predictions

Examples of correctly classified images from the CIFAR-10 test set:

![Correct Predictions](images/correct_predictions.png)

### Misclassified Predictions

Examples of incorrect predictions provide insight into visually challenging or ambiguous classes:

![Misclassified Predictions](images/misclassified_predictions.png)

---

## Training Strategy

The project uses a two-stage transfer learning pipeline.

### Stage 1 — Feature Extraction

During the first stage, the pretrained ResNet18 backbone remains frozen. Only the final classification layer is trained, allowing the model to adapt its pretrained visual representations to the CIFAR-10 classes while preserving the knowledge learned from ImageNet.

| Configuration         | Value                       |
| ----------------------- | ---------------------------- |
| Backbone                | Frozen                       |
| Trainable Component     | Final classification layer   |
| Trainable Parameters    | 5,130                        |
| Frozen Parameters       | 11,176,512                   |
| Epochs                  | 5                             |
| Learning Rate           | 1e-3                         |

### Stage 2 — Selective Fine-Tuning

After feature extraction, the final ResNet block (`layer4`) is unfrozen. Earlier layers remain frozen while `layer4` and the classifier are trained together. Differential learning rates are used so that the pretrained backbone receives smaller updates than the classification layer.

| Configuration              | Value      |
| ---------------------------- | ---------- |
| Unfrozen Backbone Layer      | `layer4`   |
| Earlier Layers               | Frozen     |
| Classifier                   | Trainable  |
| Backbone Learning Rate       | 1e-5       |
| Classifier Learning Rate     | 1e-4       |
| Epochs                       | 10         |

This strategy allows higher-level visual features to adapt to the CIFAR-10 dataset while preserving useful lower-level features learned during ImageNet pretraining.

---

## Training Results

### Stage 1

During Stage 1, only the final classification layer was trained while the pretrained ResNet18 backbone remained frozen. The curves below show the training and validation behavior during the feature extraction phase.

| Loss Curve | Accuracy Curve |
| :---: | :---: |
| ![Stage 1 Loss](images/stage_1_loss_curve.png) | ![Stage 1 Accuracy](images/stage_1_accuracy_curve.png) |

A separate Stage 1 learning-rate curve is not included since Stage 1 uses a single fixed learning rate throughout — the loss and accuracy curves are more informative for this stage.

### Stage 2

During Stage 2, the final ResNet block (`layer4`) was unfrozen and fine-tuned together with the classification layer. The curves below show how the model continued to improve during selective fine-tuning.

| Loss Curve | Accuracy Curve |
| :---: | :---: |
| ![Stage 2 Loss](images/stage_2_loss_curve.png) | ![Stage 2 Accuracy](images/stage_2_accuracy_curve.png) |

**Learning-Rate Schedule** — visualizes the adjustments applied by the `ReduceLROnPlateau` scheduler during fine-tuning:

![Stage 2 Learning Rate Curve](images/stage2_learning_rate_curve.png)

---

## Confusion Matrix and Evaluation Analysis

The confusion matrix provides a detailed view of the model's predictions across all CIFAR-10 classes.

![CIFAR-10 Confusion Matrix](images/confusion_matrix.png)

The model performs strongly across most categories, with particularly high accuracy for **automobile, ship, airplane, truck, horse, and frog**. More challenging classes include **cat**, **bird**, **dog**, and **deer**, where visual similarity and variation can make classification more difficult.

The evaluation pipeline also generates:

- Test loss
- Test accuracy
- Classification report
- Per-class accuracy
- Confusion matrix
- Correct prediction visualizations
- Misclassified prediction visualizations

The classification report is saved to `reports/classification_report.txt`.

---

## Dataset

The project uses the **CIFAR-10** dataset, which contains **60,000 RGB images** across 10 object classes.

**Classes:** Airplane · Automobile · Bird · Cat · Deer · Dog · Frog · Horse · Ship · Truck

| Split       | Number of Images |
| ------------ | ----------------- |
| Training     | 40,000             |
| Validation   | 10,000             |
| Test         | 10,000             |
| **Total**    | **60,000**         |

CIFAR-10 images are resized to **224 × 224** to match the input size expected by the pretrained ResNet18 model.

---

## Model Architecture

The model is based on **ResNet18** from TorchVision.

| Property               | Value                    |
| ------------------------ | -------------------------- |
| Architecture             | ResNet18                    |
| Pretraining              | ImageNet                    |
| Input Image Size         | 224 × 224                   |
| Number of Classes        | 10                           |
| Total Parameters         | 11,181,642                  |
| Classification Layer     | Replaced for CIFAR-10       |

The original ResNet18 classification layer is replaced with a new layer configured for the 10 CIFAR-10 classes, then trained using the two-stage strategy described above.

---

## Final Per-Class Accuracy

| Class       | Accuracy |
| ------------ | -------- |
| Airplane     | 94.10%   |
| Automobile   | 95.40%   |
| Bird         | 86.90%   |
| Cat          | 77.50%   |
| Deer         | 89.80%   |
| Dog          | 88.60%   |
| Frog         | 93.90%   |
| Horse        | 94.10%   |
| Ship         | 95.20%   |
| Truck        | 94.00%   |

The strongest performance was achieved on **Automobile** and **Ship**, while **Cat** proved to be the most challenging class.

---

## Project Structure

```
transfer-learning-cifar10/
│
├── config.py
├── main.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── src/
│   ├── dataset.py
│   ├── engine.py
│   ├── evaluate.py
│   ├── model.py
│   ├── utils.py
│   └── visualize.py
│
├── images/
│   ├── misclassified_predictions.png
│   ├── correct_predictions.png
│   ├── confusion_matrix.png
│   ├── stage_1_loss_curve.png
│   ├── stage_1_accuracy_curve.png
│   ├── stage_2_loss_curve.png
│   ├── stage_2_accuracy_curve.png
│   └── stage2_learning_rate_curve.png
│
└── reports/
    └── classification_report.txt
```

The following directories are generated locally at runtime and are not included in the repository:

- `data/`
- `checkpoints/`
- `__pycache__/`

---

## Configuration

The main experiment configuration is managed through `config.py`, including:

- Random seed
- Dataset configuration
- Batch size
- Number of epochs
- Learning rates
- Weight decay
- Early stopping patience
- Learning-rate scheduler settings
- Model checkpoint paths
- Training or evaluation-only mode

The experiment uses a fixed random seed: `seed = 42`

### Optimization Configuration

| Setting                    | Value               |
| ---------------------------- | --------------------- |
| Optimizer                    | AdamW                  |
| Weight Decay                 | 1e-4                   |
| Learning-Rate Scheduler      | ReduceLROnPlateau      |
| Scheduler Patience           | 2                       |
| Scheduler Factor             | 0.1                     |
| Early Stopping Patience      | 5                       |

### Learning Rates

| Stage    | Component              | Learning Rate |
| --------- | ------------------------ | -------------- |
| Stage 1   | Classification Layer     | 1e-3            |
| Stage 2   | ResNet `layer4`          | 1e-5            |
| Stage 2   | Classification Layer     | 1e-4            |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/samimirza10/transfer-learning-cifar10.git
cd transfer-learning-cifar10
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

To train the model, set `run_training = True` in `config.py`, then run:

```bash
python main.py
```

The complete training pipeline performs the following steps:

1. Download and prepare CIFAR-10.
2. Create training and validation splits.
3. Load pretrained ResNet18.
4. Replace the classification layer.
5. Perform Stage 1 feature extraction.
6. Save the best Stage 1 checkpoint.
7. Unfreeze `layer4`.
8. Perform Stage 2 fine-tuning with differential learning rates.
9. Save the best Stage 2 checkpoint.
10. Load the best final model.
11. Evaluate on the test set.
12. Generate reports and visualizations.

---

## Evaluation-Only Mode

The project also supports evaluating a previously saved model without re-running training.

Set `run_training = False` in `config.py`, then run:

```bash
python main.py
```

The evaluation pipeline loads the saved final model and generates:

- Test loss
- Test accuracy
- Classification report
- Per-class accuracy
- Confusion matrix
- Correct prediction visualizations
- Misclassified prediction visualizations

This allows the evaluation process to be reproduced independently of model training.

---

## Reproducibility

The project incorporates several practices to support reproducible experiments:

- Fixed random seed (`42`)
- Controlled dataset splitting
- Centralized configuration
- Modular training and evaluation pipelines
- Best-model checkpointing
- Separate training and evaluation modes

---

## Key Concepts Demonstrated

- Transfer learning
- Feature extraction
- Fine-tuning
- Selective layer unfreezing
- Pretrained convolutional neural networks
- Residual neural networks
- Differential learning rates
- Parameter freezing and trainable parameter analysis
- AdamW optimization
- Weight decay
- Learning-rate scheduling
- Early stopping
- Model checkpointing
- Training and validation monitoring
- Multi-class image classification
- Classification metrics
- Macro and weighted F1-scores
- Per-class performance analysis
- Confusion matrix interpretation
- Error analysis through misclassified examples
- Modular PyTorch project design
- Reproducible deep learning experiments

---

## Key Takeaways

- **Transfer learning enables pretrained models to be adapted efficiently to new datasets.**
- **Feature extraction provides an effective starting point by training only the task-specific classification layer.**
- **Selective fine-tuning allows higher-level features to adapt while preserving useful pretrained representations.**
- **Differential learning rates help fine-tune pretrained layers more conservatively than newly initialized layers.**
- **Loss and accuracy curves provide insight into training and validation behavior across both transfer learning stages.**
- **The Stage 2 learning-rate curve visualizes optimization adjustments during fine-tuning.**
- **Per-class metrics and confusion matrices provide deeper insight than overall accuracy alone.**
- **Visualizing correct and incorrect predictions supports practical error analysis.**
- **A modular project structure improves maintainability, reproducibility, and extensibility.**

---

## License

This project is licensed under the [MIT License](LICENSE).
