# CIFAR-10 Image Classification with Transfer Learning and Fine-Tuning

<p align="center">
  <img src="images/confusion_matrix.png" width="750">
</p>

<p align="center">
  <b>Transfer Learning • Fine-Tuning • ResNet18 • PyTorch</b>
</p>

<p align="center">
  A modular deep learning project that applies a two-stage transfer learning strategy
  using a pretrained ResNet18 model to classify images from the CIFAR-10 dataset.
</p>

---

## 📌 Project Highlights

- 🧠 Pretrained **ResNet18** with ImageNet weights
- 🔒 Stage 1: Feature Extraction
- 🔓 Stage 2: Selective Fine-Tuning of `layer4`
- 📉 Differential Learning Rates
- ⚡ AdamW Optimizer
- 📊 ReduceLROnPlateau Scheduler
- 🛑 Early Stopping
- 💾 Best Model Checkpointing
- 📈 Training and Validation Monitoring
- 🔍 Classification Report and Per-Class Accuracy
- 🧩 Confusion Matrix Analysis
- 🖼️ Correct and Misclassified Prediction Visualization
- 🔁 Reproducible Training Pipeline
- 🚀 Evaluation-Only Mode

---

# 📊 Results

The final fine-tuned ResNet18 model achieved the following performance on the CIFAR-10 test set:

| Metric | Result |
|---|---:|
| **Test Accuracy** | **90.95%** |
| **Test Loss** | **0.2739** |
| **Macro F1-Score** | **90.92%** |
| **Weighted F1-Score** | **90.92%** |

The model achieved strong performance across most CIFAR-10 classes, particularly on automobiles, ships, airplanes, horses, and trucks.

---

# 🖼️ Prediction Visualizations

## Correct Predictions

Examples of images correctly classified by the final fine-tuned model.

<p align="center">
  <img src="images/correct_predictions.png" width="900">
</p>

Although CIFAR-10 images are originally only **32 × 32 pixels**, they are resized to **224 × 224** before being passed into ResNet18. Enlarging these low-resolution images for visualization can make them appear blurry, which is expected.

---

## Misclassified Predictions

Examples of challenging images that the model classified incorrectly.

<p align="center">
  <img src="images/misclassified_predictions.png" width="900">
</p>

Most errors occur between visually similar classes, particularly among animal categories such as cats, dogs, birds, and deer.

---

# 📈 Training Results

The model was trained using a two-stage transfer learning strategy.

---

## Stage 1 — Feature Extraction

During the first stage:

- The pretrained ResNet18 backbone was frozen.
- Only the final classification layer was trained.
- The pretrained network acted as a fixed feature extractor.

### Parameter Summary

Training and Validation Loss
<p align="center"> <img src="images/stage_1_loss_curve.png" width="750"> </p>
Training and Validation Accuracy
<p align="center"> <img src="images/stage_1_accuracy_curve.png" width="750"> </p>
Learning Rate History
<p align="center"> <img src="images/stage1_learning_rate_curve.png" width="750"> </p>
Stage 2 — Fine-Tuning

During the second stage:

The final ResNet block, layer4, was unfrozen.
The classifier remained trainable.
Earlier layers remained frozen.
Differential learning rates were applied.
Differential Learning Rates
Component	Learning Rate
Pretrained layer4	1e-5
Classification Layer	1e-4

Using a smaller learning rate for pretrained layers helps preserve useful ImageNet representations while allowing higher-level features to adapt to the CIFAR-10 dataset.

Training and Validation Loss
<p align="center"> <img src="images/stage_2_loss_curve.png" width="750"> </p>
Training and Validation Accuracy
<p align="center"> <img src="images/stage_2_accuracy_curve.png" width="750"> </p>
Learning Rate History
<p align="center"> <img src="images/stage2_learning_rate_curve.png" width="750"> </p>
🔍 Confusion Matrix

The confusion matrix provides a detailed view of the model's performance across all CIFAR-10 classes.

<p align="center"> <img src="images/confusion_matrix.png" width="850"> </p>

The model performs strongly across most categories.

The most difficult classification occurs for:

Cat — 77.50%
Bird — 86.90%
Dog — 88.60%

These errors are expected because several CIFAR-10 animal classes contain similar visual characteristics and the original images have a relatively low resolution.

🧠 Project Overview

CIFAR-10 is a benchmark image classification dataset containing 60,000 RGB images across 10 classes:

Class	Class
✈️ Airplane	🚗 Automobile
🐦 Bird	🐱 Cat
🦌 Deer	🐶 Dog
🐸 Frog	🐴 Horse
🚢 Ship	🚚 Truck

The dataset was divided into the following splits:

Dataset Split	Number of Images
Training	40,000
Validation	10,000
Test	10,000
Total	60,000

Instead of training a convolutional neural network entirely from scratch, this project uses a ResNet18 model pretrained on ImageNet.

The pretrained network already contains useful visual representations learned from a large-scale dataset. These learned features are adapted to the CIFAR-10 classification task through transfer learning and selective fine-tuning.

⚙️ Training Pipeline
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
🔄 Two-Stage Transfer Learning Strategy
Stage 1 — Feature Extraction

In the first training stage:

The pretrained ResNet18 backbone is frozen.
Only the final classification layer is trainable.
The pretrained network acts as a fixed feature extractor.
The new classifier learns to map extracted features to the 10 CIFAR-10 classes.
Trainable Parameters: 5,130
Frozen Parameters:    11,176,512

This allows the model to adapt to the new classification task while preserving useful visual representations learned from ImageNet.

Stage 2 — Fine-Tuning

In the second training stage:

The final ResNet block, layer4, is unfrozen.
The classification layer remains trainable.
Earlier layers remain frozen.
Differential learning rates are applied.
Pretrained layer4 → Learning Rate: 1e-5
Classifier         → Learning Rate: 1e-4

Using a smaller learning rate for pretrained layers helps prevent large destructive updates to previously learned representations.

🏗️ Model Architecture

The project uses a pretrained ResNet18 architecture with a modified classification head.

Input Image
     │
     ▼
Pretrained ResNet18 Backbone
     │
     ▼
Residual Feature Extraction
     │
     ▼
Final ResNet Block
(layer4 fine-tuning)
     │
     ▼
Adaptive Average Pooling
     │
     ▼
Fully Connected Layer
     │
     ▼
10 CIFAR-10 Classes
Model Statistics
Property	Value
Model	ResNet18
Pretrained Weights	ImageNet
Total Parameters	11,181,642
Number of Classes	10
Input Image Size	224 × 224
📈 Final Per-Class Accuracy
Class	Accuracy
Airplane	94.10%
Automobile	95.40%
Bird	86.90%
Cat	77.50%
Deer	89.80%
Dog	88.60%
Frog	93.90%
Horse	94.10%
Ship	95.20%
Truck	94.00%
Strongest Classes
🚗 Automobile — 95.40%
🚢 Ship — 95.20%
✈️ Airplane — 94.10%
🐴 Horse — 94.10%
🚚 Truck — 94.00%
Most Challenging Class

🐱 Cat — 77.50%

This reflects one of the challenges of CIFAR-10, where several classes contain visually similar objects and animals within relatively low-resolution images.

🧰 Technologies Used
Python
PyTorch
TorchVision
NumPy
Matplotlib
Scikit-learn
TorchInfo
📁 Project Structure
transfer_learning_cifar10/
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
│   ├── confusion_matrix.png
│   ├── correct_predictions.png
│   ├── misclassified_predictions.png
│   ├── stage1_learning_rate_curve.png
│   ├── stage2_learning_rate_curve.png
│   ├── stage_1_accuracy_curve.png
│   ├── stage_1_loss_curve.png
│   ├── stage_2_accuracy_curve.png
│   └── stage_2_loss_curve.png
│
└── reports/
    └── classification_report.txt

The following directories are generated locally and excluded from version control:

data/
checkpoints/
__pycache__/
⚙️ Configuration

The main training configuration is defined in config.py.

Key parameters include:

seed = 42


batch_size = 64
image_size = 224
validation_split = 0.2


model_name = "resnet18"
pretrained = True


# Stage 1
stage1_epochs = 5
stage1_learning_rate = 1e-3


# Stage 2
stage2_epochs = 10
stage2_backbone_lr = 1e-5
stage2_classifier_lr = 1e-4


# Regularization
weight_decay = 1e-4


# Learning Rate Scheduler
scheduler_name = "ReduceLROnPlateau"
scheduler_patience = 2
scheduler_factor = 0.1


# Early Stopping
early_stopping_patience = 5
🚀 Installation

Clone the repository:

git clone <YOUR_REPOSITORY_URL>

Move into the project directory:

cd transfer_learning_cifar10

Create a virtual environment:

python -m venv venv

Activate the environment.

Windows
venv\Scripts\activate
Linux / macOS
source venv/bin/activate

Install the required dependencies:

pip install -r requirements.txt
▶️ Training

To train the model, set the following in config.py:

run_training = True

Then run:

python main.py

The training pipeline will:

Download and prepare the CIFAR-10 dataset.
Split the training data into training and validation sets.
Load a pretrained ResNet18 model.
Replace the final classification layer for CIFAR-10.
Perform Stage 1 feature extraction.
Save the best Stage 1 checkpoint.
Unfreeze layer4.
Perform Stage 2 fine-tuning using differential learning rates.
Save the best Stage 2 checkpoint.
Load the best final model.
Evaluate the model on the test set.
Generate evaluation reports and visualizations.
🔎 Evaluation-Only Mode

The project supports evaluating a previously trained model without retraining.

Set the following in config.py:

run_training = False

Then run:

python main.py

The pipeline will load the saved model checkpoint and generate:

Test Loss
Test Accuracy
Classification Report
Per-Class Accuracy
Confusion Matrix
Correct Prediction Visualizations
Misclassified Prediction Visualizations

This allows the trained model to be evaluated independently from the training process.

🔁 Reproducibility

The project uses a fixed random seed:

seed = 42

The seed is configured through a dedicated utility function to improve reproducibility across training runs.

📚 Key Concepts Demonstrated

This project demonstrates practical implementation of:

Transfer Learning
Feature Extraction
Fine-Tuning
Pretrained CNNs
ResNet Architecture
Freezing and Unfreezing Layers
Differential Learning Rates
Batch Normalization Handling
AdamW Optimization
Weight Decay
Learning Rate Scheduling
Early Stopping
Model Checkpointing
Training and Validation Monitoring
Classification Metrics
Per-Class Evaluation
Confusion Matrices
Prediction Visualization
Reproducibility
Modular Deep Learning Project Design
💡 Key Takeaways

This project demonstrates how pretrained deep learning models can be effectively adapted to a new classification task through a structured transfer learning workflow.

The main lessons demonstrated are:

Pretrained models provide powerful feature representations that can be reused for new tasks.
Feature extraction provides an efficient starting point when adapting a pretrained model.
Selective fine-tuning allows higher-level features to adapt without retraining the entire network.
Differential learning rates help protect pretrained features while allowing newly added layers to learn more aggressively.
Model evaluation should go beyond overall accuracy, including per-class metrics, confusion matrices, and prediction analysis.
A modular project structure makes deep learning experiments easier to maintain, reproduce, and extend.
📄 License

This project is licensed under the MIT License.



Just make sure that when you paste this into GitHub, you use the **Edit `README.md`** option and save/commit the changes through GitHub's website.


The image links such as:


```markdown
<img src="images/confusion_matrix.png" width="850">

```text
Trainable Parameters: 5,130
Frozen Parameters:    11,176,512
