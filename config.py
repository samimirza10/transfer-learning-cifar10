from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # =========================
    # Reproducibility
    # =========================
    seed: int = 42

    # =========================
    # Data
    # =========================
    data_dir: Path = Path("data")
    batch_size: int = 64
    num_workers: int = 2
    image_size: int = 224
    num_classes: int = 10
    validation_split: float = 0.2
    run_training: bool = True
    final_model_path: Path = Path(
        "checkpoints/stage2_best.pth"
    )

    class_names: list = field(
        default_factory=lambda: [
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ]
    )

    # =========================
    # Model
    # =========================
    model_name: str = "resnet18"
    pretrained: bool = True

    # =========================
    # Stage 1: Feature Extraction
    # =========================
    stage1_epochs: int = 5
    stage1_learning_rate: float = 1e-3

    # =========================
    # Stage 2: Fine-Tuning
    # =========================
    stage2_epochs: int = 10

    # Smaller learning rate for pretrained backbone
    stage2_backbone_lr: float = 1e-5

    # Larger learning rate for new classifier
    stage2_classifier_lr: float = 1e-4

    # =========================
    # Regularization
    # =========================
    weight_decay: float = 1e-4

    # =========================
    # Learning Rate Scheduler
    # =========================
    scheduler_name: str = "ReduceLROnPlateau"
    scheduler_patience: int = 2
    scheduler_factor: float = 0.1

    # =========================
    # Early Stopping
    # =========================
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4

    # =========================
    # Directories
    # =========================
    checkpoint_dir: Path = Path("checkpoints")
    images_dir: Path = Path("images")
    reports_dir: Path = Path("reports")