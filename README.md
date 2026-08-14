CIFAR-10 Image Classification using Transfer Learning with PyTorch

A deep learning project demonstrating transfer learning and fine-tuning with a pretrained ResNet18 model on the CIFAR-10 image classification dataset.

The project follows a professional two-stage training pipeline:

Feature Extraction — Freeze the pretrained ResNet18 backbone and train only the new classification layer.
Fine-Tuning — Unfreeze the final ResNet block and fine-tune the model using differential learning rates.

The project includes a modular training pipeline, checkpointing, learning-rate scheduling, early stopping, comprehensive evaluation, visualization, reproducibility, and an evaluation-only mode.

📌 Project Results

The final fine-tuned ResNet18 model achieved:

Metric	Result
Test Accuracy	90.95%
Test Loss	0.2739
Macro F1-Score	90.92%
Weighted F1-Score	90.92%

The model performs particularly well on visually distinctive classes such as automobile, ship, truck, airplane, frog, and horse.

The most challenging class is cat, which is commonly confused with visually similar animal classes such as dogs.

🖼️ Sample Predictions

The project includes visualizations of both correctly classified and misclassified examples.

Correct Predictions

These examples demonstrate the model's ability to correctly classify images across multiple CIFAR-10 categories.

Misclassified Predictions

Misclassified examples are particularly useful for understanding the limitations of the model and identifying visually similar classes.

📊 Training Results

The model was trained in two stages.

Stage 1 — Feature Extraction

During the first stage, the pretrained ResNet18 backbone was frozen and only the final classification layer was trained.

Training and Validation Loss

Training and Validation Accuracy

Learning Rate

Stage 2 — Fine-Tuning

During the second stage, the final ResNet block (layer4) was unfrozen.

Different learning rates were applied to:

Pretrained ResNet layers
Newly added classification layer

This allows the pretrained features to adapt gradually while preserving useful representations learned from ImageNet.

Training and Validation Loss

Training and Validation Accuracy

Learning Rate

🔍 Confusion Matrix

The confusion matrix provides a detailed view of the model's classification performance across all CIFAR-10 classes.

The model performs strongly across most categories, with the largest classification challenges occurring between visually similar animal classes.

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

The dataset is divided into:

Dataset Split	Images
Training	40,000
Validation	10,000
Test	10,000
Total	60,000

Instead of training a convolutional neural network entirely from scratch, this project uses a ResNet18 model pretrained on ImageNet.

The pretrained model already contains useful visual features learned from a large-scale dataset. These learned representations are adapted to the CIFAR-10 classification task through transfer learning.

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
       ├───────────────┐
       │               │
       ▼               ▼
Stage 1            Stage 2
Feature            Fine-Tuning
Extraction         layer4 + Classifier
       │               │
       └───────┬───────┘
               ▼
        Model Evaluation
               │
       ┌───────┼────────┐
       ▼       ▼        ▼
Classification  Per-Class  Confusion
Report          Accuracy   Matrix
               │
               ▼
        Prediction Visualizations
🔄 Two-Stage Transfer Learning Strategy
Stage 1 — Feature Extraction

In the first training stage:

The pretrained ResNet18 backbone is frozen.
Only the final classification layer is trainable.
The model learns to map pretrained visual features to the CIFAR-10 classes.
Trainable Parameters
Trainable parameters: 5,130
Frozen parameters:    11,176,512

This allows the model to adapt to CIFAR-10 without significantly modifying the pretrained ImageNet representations.

Stage 2 — Fine-Tuning

In the second training stage:

The final ResNet block (layer4) is unfrozen.
The classification layer remains trainable.
Differential learning rates are applied.
Pretrained layer4 → Smaller learning rate
Classifier         → Larger learning rate

Configuration:

Backbone Learning Rate:   1e-5
Classifier Learning Rate: 1e-4

This approach allows the higher-level pretrained features to adapt gradually to the CIFAR-10 dataset while reducing the risk of destroying useful pretrained representations.

🏗️ Model Architecture

The project uses:

Pretrained ResNet18
        │
        ▼
Feature Extraction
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
Total Parameters:     11,181,642
Trainable Parameters: 11,181,642
Model:                ResNet18
Pretrained:           ImageNet
Number of Classes:    10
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

The most difficult class was:

Cat — 77.50%

This reflects one of the inherent challenges of CIFAR-10: several animal categories contain significant visual similarity, particularly at the dataset's original low resolution.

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

git clone <your-repository-url>
cd transfer_learning_cifar10

Create a virtual environment:

python -m venv venv

Activate it.

Windows
venv\Scripts\activate
Linux / macOS
source venv/bin/activate

Install the required dependencies:

pip install -r requirements.txt
▶️ Running the Project

To train the model from scratch:

In config.py:

run_training = True

Then run:

python main.py

The pipeline will:

Download and prepare CIFAR-10.
Split the training data into training and validation sets.
Create a pretrained ResNet18 model.
Perform Stage 1 feature extraction.
Save the best Stage 1 checkpoint.
Fine-tune the final ResNet block in Stage 2.
Save the best Stage 2 checkpoint.
Evaluate the best model on the test set.
Generate evaluation reports and visualizations.
🔎 Evaluation-Only Mode

The project also supports evaluation without retraining.

In config.py:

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
Differential Learning Rates
Freezing and Unfreezing Layers
Batch Normalization Handling
AdamW Optimization
Weight Decay
Learning Rate Scheduling
Early Stopping
Model Checkpointing
Training and Validation Monitoring
Classification Metrics
Confusion Matrices
Per-Class Evaluation
Prediction Visualization
Reproducibility
Modular Deep Learning Project Design
💡 Key Takeaways

A pretrained model can transfer useful visual representations learned from a large dataset to a new classification problem.

This project demonstrates that effective transfer learning is not simply loading a pretrained model and training it. A structured strategy can improve adaptation:

Start with feature extraction to train the new classification layer.
Fine-tune selected deeper layers rather than immediately training the entire network.
Use smaller learning rates for pretrained layers to preserve useful learned features.
Use larger learning rates for newly initialized layers to allow faster adaptation.
Evaluate performance beyond overall accuracy using per-class metrics, confusion matrices, and prediction analysis.
📄 License

This project is licensed under the MIT License.
