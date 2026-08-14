from typing import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluate the model on a dataset.

    Returns:
        test_loss
        test_accuracy
        all_predictions
        all_labels
    """

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    all_predictions = []
    all_labels = []

    with torch.inference_mode():

        for images, labels in dataloader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            predictions = outputs.argmax(
                dim=1
            )

            running_loss += (
                loss.item() * images.size(0)
            )

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    test_loss = (
        running_loss / total_samples
    )

    test_accuracy = (
        correct_predictions / total_samples
    )

    return (
        test_loss,
        test_accuracy,
        np.array(all_predictions),
        np.array(all_labels),
    )


def generate_classification_report(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
) -> str:
    """
    Generate a classification report.

    Returns:
        Classification report as a formatted string.
    """

    report = classification_report(
        y_true=labels,
        y_pred=predictions,
        target_names=class_names,
        digits=4,
    )

    return report


def calculate_per_class_accuracy(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, float]:
    """
    Calculate accuracy for each class.

    Returns:
        Dictionary mapping class names to accuracy values.
    """

    per_class_accuracy = {}

    for class_index, class_name in enumerate(class_names):

        class_mask = labels == class_index

        class_total = class_mask.sum()

        class_correct = (
            predictions[class_mask] == labels[class_mask]
        ).sum()

        accuracy = (
            class_correct / class_total
            if class_total > 0
            else 0.0
        )

        per_class_accuracy[class_name] = accuracy

    return per_class_accuracy


def print_per_class_accuracy(
    per_class_accuracy: dict[str, float]
) -> None:
    """
    Print per-class accuracy.
    """

    print("\nPer-Class Accuracy")
    print("-" * 40)

    for class_name, accuracy in per_class_accuracy.items():

        print(
            f"{class_name:<12}: "
            f"{accuracy * 100:.2f}%"
        )

def save_classification_report(
    report: str,
    save_path: Path,
) -> None:
    """
    Save the classification report to a text file.
    """

    with open(
        save_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(report)

    print(
        f"\nClassification report saved to: "
        f"{save_path}"
    )