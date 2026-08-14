CIFAR-10 Image Classification using Transfer Learning with PyTorch

A deep learning project demonstrating transfer learning and fine-tuning using a pretrained ResNet18 model on the CIFAR-10 image classification dataset.

The project implements a professional two-stage training pipeline:

Feature Extraction — Freeze the pretrained ResNet18 backbone and train only the new classification layer.
Fine-Tuning — Unfreeze the final ResNet block and fine-tune it using differential learning rates.

The project is designed with a modular architecture and includes training, checkpointing, learning-rate scheduling, early stopping, comprehensive evaluation, visualization, reproducibility, and an evaluation-only mode.

📌 Results

The final fine-tuned ResNet18 model achieved the following performance on the CIFAR-10 test set:

Metric	Result
Test Accuracy	90.95%
Test Loss	0.2739
Macro F1-Score	90.92%
Weighted F1-Score	90.92%

The model achieved strong performance across most CIFAR-10 classes, particularly on automobiles, ships, airplanes, horses, and trucks.

🖼️ Prediction Visualizations
Correct Predictions

The following visualization shows examples correctly classified by the final fine-tuned model.

Misclassified Predictions

Misclassified examples provide insight into the model's limitations and highlight difficult cases, particularly between visually similar classes.

📊 Training Results

The model was trained using a two-stage transfer learning strategy.

Stage 1 — Feature Extraction

During the first stage, the pretrained ResNet18 backbone was frozen and only the final classification layer was trained.

Training and Validation Loss

Training and Validation Accuracy

Learning Rate History

Stage 2 — Fine-Tuning

During the second stage, the final ResNet block (layer4) was unfrozen and fine-tuned.

Differential learning rates were applied so that pretrained layers could adapt gradually while the classification layer learned more aggressively.

Training and Validation Loss

Training and Validation Accuracy

Learning Rate History

🔍 Confusion Matrix

The confusion matrix provides a detailed view of the model's classification performance across all CIFAR-10 classes.

The model performs strongly across most categories. The largest classification challenges occur between visually similar animal classes, particularly cats and dogs.

🧠 Project Overview

CIFAR-10 is a benchmark image classification dataset containing 60,000 RGB images across 10 classes:

Airplane
Automobile
Bird
Cat
Deer
Dog
Frog
Horse
Ship
Truck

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
Resize Images to 224 × 224
       │
       ▼
ImageNet Normalization
       │
       ▼
Pretrained ResNet18
       │
       ├─────────────────────┐
       ▼                     ▼
Stage 1                  Stage 2
Feature                  Fine-Tuning
Extraction               layer4 + Classifier
       │                     │
       └──────────┬──────────┘
                  ▼
           Model Evaluation
                  │
       ┌──────────┼───────────┐
       ▼          ▼           ▼
Classification  Per-Class   Confusion
Report          Accuracy     Matrix
                  │
                  ▼
         Prediction Visualizations
🔄 Two-Stage Transfer Learning Strategy
Stage 1 — Feature Extraction

In the first training stage:

The pretrained ResNet18 backbone is frozen.
Only the final classification layer is trainable.
The pretrained network acts as a fixed feature extractor.
The new classifier learns to map these features to the CIFAR-10 classes.
Parameter Summary
Trainable Parameters: 5,130
Frozen Parameters:    11,176,512

This allows the model to adapt to the new classification task while preserving the useful visual representations learned from ImageNet.

Stage 2 — Fine-Tuning

In the second stage:

The final ResNet block (layer4) is unfrozen.
The classification layer remains trainable.
Earlier layers remain frozen.
Differential learning rates are applied.
Pretrained layer4  → Smaller learning rate
Classifier         → Larger learning rate
Learning Rates
Backbone Learning Rate:   1e-5
Classifier Learning Rate: 1e-4

Using a smaller learning rate for pretrained layers helps preserve useful pretrained representations while allowing higher-level features to adapt to the CIFAR-10 dataset.

🏗️ Model Architecture

The project uses a pretrained ResNet18 architecture.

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

The strongest performance was achieved on:

Automobile — 95.40%
Ship — 95.20%
Airplane — 94.10%
Horse — 94.10%
Truck — 94.00%

The most challenging class was:

Cat — 77.50%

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


stage1_epochs = 5
stage1_learning_rate = 1e-3


stage2_epochs = 10


stage2_backbone_lr = 1e-5
stage2_classifier_lr = 1e-4


weight_decay = 1e-4


scheduler_name = "ReduceLROnPlateau"
scheduler_patience = 2
scheduler_factor = 0.1


early_stopping_patience = 5
🚀 Installation

Clone the repository:

git clone <YOUR_REPOSITORY_URL>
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
Split the original training set into training and validation sets.
Load a pretrained ResNet18 model.
Replace the final classification layer for CIFAR-10.
Perform Stage 1 feature extraction.
Save the best Stage 1 checkpoint.
Unfreeze layer4.
Perform Stage 2 fine-tuning with differential learning rates.
Save the best Stage 2 checkpoint.
Load the best final model.
Evaluate the model on the test set.
Generate evaluation reports and visualizations.
🔎 Evaluation-Only Mode

The project also supports evaluating a previously trained model without retraining.

Set the following in config.py:

run_training = False

Then run:

python main.py

The pipeline loads the saved final model checkpoint and generates:

Test loss
Test accuracy
Classification report
Per-class accuracy
Confusion matrix
Correct prediction visualizations
Misclassified prediction visualizations
🔁 Reproducibility

The project uses a fixed random seed:

seed = 42

The seed is configured through a dedicated utility function to improve reproducibility across training runs.

📌 Key Concepts Demonstrated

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

This project demonstrates how pretrained deep learning models can be adapted to a new classification task through a structured transfer learning workflow.

The main lessons demonstrated are:

Pretrained models provide powerful feature representations that can be reused for new tasks.
Feature extraction is an effective starting point when adapting a pretrained model.
Selective fine-tuning allows higher-level features to adapt without retraining the entire network.
Differential learning rates help protect pretrained features while allowing newly added layers to learn more quickly.
Model evaluation should go beyond overall accuracy, using per-class metrics, confusion matrices, and prediction analysis.
📄 License

This project is licensed under the MIT License.
