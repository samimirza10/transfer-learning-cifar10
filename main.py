import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import Config

from src.dataset import get_dataloaders

from src.engine import fit

from src.evaluate import (
    calculate_per_class_accuracy,
    evaluate_model,
    generate_classification_report,
    print_per_class_accuracy,
    save_classification_report,
)

from src.model import (
    create_model,
    freeze_backbone,
    get_fine_tuning_parameter_groups,
    get_trainable_parameters,
    unfreeze_layer4,
)

from src.utils import (
    create_directories,
    get_device,
    print_model_summary,
    print_parameter_summary,
    set_seed,
)

from src.visualize import (
    collect_predictions,
    plot_confusion_matrix,
    plot_learning_rate_history,
    plot_training_history,
    visualize_predictions,
)


def main():

    # ==================================================
    # Configuration
    # ==================================================

    config = Config()

    # ==================================================
    # Setup
    # ==================================================

    set_seed(config.seed)

    device = get_device()

    create_directories(
        config.data_dir,
        config.checkpoint_dir,
        config.images_dir,
        config.reports_dir,
    )

    # ==================================================
    # Dataset
    # ==================================================

    train_loader, val_loader, test_loader = get_dataloaders(
        config
    )

    # ==================================================
    # Model
    # ==================================================

    model = create_model(config)

    model = model.to(device)

    print("\nInitial Model")

    print_parameter_summary(model)

    print_model_summary(
        model,
        input_size=(
            1,
            3,
            config.image_size,
            config.image_size,
        ),
    )

    # ==================================================
    # Loss Function
    # ==================================================

    criterion = nn.CrossEntropyLoss()

    # ==================================================
    # Training Pipeline
    # ==================================================

    if config.run_training:

        # ==================================================
        # Stage 1: Feature Extraction
        # ==================================================

        print("\n" + "=" * 60)
        print("STAGE 1: FEATURE EXTRACTION")
        print("=" * 60)

        # Freeze pretrained backbone
        freeze_backbone(model)

        print_parameter_summary(model)

        # Train only parameters with requires_grad=True
        stage1_optimizer = AdamW(
            get_trainable_parameters(model),
            lr=config.stage1_learning_rate,
            weight_decay=config.weight_decay,
        )

        stage1_scheduler = ReduceLROnPlateau(
            stage1_optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )

        stage1_checkpoint = (
            config.checkpoint_dir /
            "stage1_best.pth"
        )

        stage1_history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=stage1_optimizer,
            scheduler=stage1_scheduler,
            device=device,
            num_epochs=config.stage1_epochs,
            checkpoint_path=stage1_checkpoint,
            early_stopping_patience=(
                config.early_stopping_patience
            ),
            early_stopping_min_delta=(
                config.early_stopping_min_delta
            ),
            freeze_batchnorm=True,
        )

        # ==================================================
        # Stage 1 Visualizations
        # ==================================================

        plot_training_history(
            history=stage1_history,
            save_path=config.images_dir,
            title_prefix="Stage 1",
        )

        plot_learning_rate_history(
            history=stage1_history,
            save_path=config.images_dir,
            filename="stage1_learning_rate_curve.png",
        )

        # ==================================================
        # Load Best Stage 1 Model
        # ==================================================

        print("\nLoading best Stage 1 checkpoint...")

        stage1_checkpoint_data = torch.load(
            stage1_checkpoint,
            map_location=device,
        )

        model.load_state_dict(
            stage1_checkpoint_data["model_state_dict"]
        )

        # ==================================================
        # Stage 2: Fine-Tuning
        # ==================================================

        print("\n" + "=" * 60)
        print("STAGE 2: FINE-TUNING")
        print("=" * 60)

        # Unfreeze final ResNet block
        unfreeze_layer4(model)

        print_parameter_summary(model)

        # Differential learning rates
        stage2_optimizer = AdamW(
            get_fine_tuning_parameter_groups(
                model,
                config,
            ),
            weight_decay=config.weight_decay,
        )

        stage2_scheduler = ReduceLROnPlateau(
            stage2_optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )

        # Use the configured final checkpoint path
        stage2_checkpoint = config.final_model_path

        stage2_history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=stage2_optimizer,
            scheduler=stage2_scheduler,
            device=device,
            num_epochs=config.stage2_epochs,
            checkpoint_path=stage2_checkpoint,
            early_stopping_patience=(
                config.early_stopping_patience
            ),
            early_stopping_min_delta=(
                config.early_stopping_min_delta
            ),
            freeze_batchnorm=False,
        )

        # ==================================================
        # Stage 2 Visualizations
        # ==================================================

        plot_training_history(
            history=stage2_history,
            save_path=config.images_dir,
            title_prefix="Stage 2",
        )

        plot_learning_rate_history(
            history=stage2_history,
            save_path=config.images_dir,
            filename="stage2_learning_rate_curve.png",
        )

        # ==================================================
        # Load Best Final Model
        # ==================================================

        print("\nLoading best Stage 2 checkpoint...")

        stage2_checkpoint_data = torch.load(
            config.final_model_path,
            map_location=device,
        )

        model.load_state_dict(
            stage2_checkpoint_data["model_state_dict"]
        )

    else:

        # ==================================================
        # Evaluation-Only Mode
        # ==================================================

        print("\n" + "=" * 60)
        print("EVALUATION-ONLY MODE")
        print("=" * 60)

        if not config.final_model_path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: "
                f"{config.final_model_path}"
            )

        print(
            f"\nLoading checkpoint: "
            f"{config.final_model_path}"
        )

        checkpoint = torch.load(
            config.final_model_path,
            map_location=device,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    # ==================================================
    # Final Test Evaluation
    # ==================================================

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)

    test_loss, test_accuracy, predictions, labels = (
        evaluate_model(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
        )
    )

    print(
        f"\nTest Loss: {test_loss:.4f}"
    )

    print(
        f"Test Accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

    # ==================================================
    # Classification Report
    # ==================================================

    report = generate_classification_report(
        labels=labels,
        predictions=predictions,
        class_names=config.class_names,
    )

    print("\nClassification Report")
    print("-" * 60)
    print(report)

    save_classification_report(
        report=report,
        save_path=(
            config.reports_dir /
            "classification_report.txt"
        ),
    )

    # ==================================================
    # Per-Class Accuracy
    # ==================================================

    per_class_accuracy = calculate_per_class_accuracy(
        labels=labels,
        predictions=predictions,
        class_names=config.class_names,
    )

    print_per_class_accuracy(
        per_class_accuracy
    )

    # ==================================================
    # Confusion Matrix
    # ==================================================

    plot_confusion_matrix(
        labels=labels,
        predictions=predictions,
        class_names=config.class_names,
        save_path=(
            config.images_dir /
            "confusion_matrix.png"
        ),
    )

    # ==================================================
    # Collect Predictions for Visualization
    # ==================================================

    (
        visualization_predictions,
        visualization_labels,
        visualization_images,
    ) = collect_predictions(
        model=model,
        dataloader=test_loader,
        device=device,
    )

    # ==================================================
    # Correct Predictions
    # ==================================================

    visualize_predictions(
        images=visualization_images,
        labels=visualization_labels,
        predictions=visualization_predictions,
        class_names=config.class_names,
        save_path=(
            config.images_dir /
            "correct_predictions.png"
        ),
        correct=True,
        num_images=16,
    )

    # ==================================================
    # Misclassified Predictions
    # ==================================================

    visualize_predictions(
        images=visualization_images,
        labels=visualization_labels,
        predictions=visualization_predictions,
        class_names=config.class_names,
        save_path=(
            config.images_dir /
            "misclassified_predictions.png"
        ),
        correct=False,
        num_images=16,
    )

    # ==================================================
    # Completion Message
    # ==================================================

    print("\n" + "=" * 60)

    if config.run_training:

        print(
            "TRAINING AND EVALUATION "
            "COMPLETED SUCCESSFULLY"
        )

    else:

        print(
            "EVALUATION COMPLETED "
            "SUCCESSFULLY"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()