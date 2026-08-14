from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader


# ImageNet normalization statistics
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    """
    Convert an ImageNet-normalized tensor back into
    a displayable image.

    Args:
        image: Tensor with shape (C, H, W).

    Returns:
        NumPy image with shape (H, W, C).
    """

    image = image.detach().cpu().numpy()

    # Convert from (C, H, W) to (H, W, C)
    image = np.transpose(image, (1, 2, 0))

    # Reverse ImageNet normalization
    image = image * IMAGENET_STD + IMAGENET_MEAN

    # Ensure valid pixel range
    image = np.clip(image, 0, 1)

    return image


def plot_training_history(
    history: dict,
    save_path: Path,
    title_prefix: str = "",
) -> None:
    """
    Plot training and validation loss and accuracy.
    """

    epochs = range(
        1,
        len(history["train_loss"]) + 1
    )

    # Loss plot
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_loss"],
        label="Train Loss",
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    title = "Training and Validation Loss"

    if title_prefix:
        title = f"{title_prefix} - {title}"

    plt.title(title)
    plt.legend()
    plt.grid(True)

    prefix = title_prefix.lower().replace(" ", "_")

    loss_filename = (
        f"{prefix}_loss_curve.png"
        if prefix
        else "loss_curve.png"
    )

    loss_path = save_path / loss_filename

    plt.savefig(
        loss_path,
        bbox_inches="tight",
        dpi=300,
    )

    plt.close()

    # Accuracy plot
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_accuracy"],
        label="Train Accuracy",
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    title = "Training and Validation Accuracy"

    if title_prefix:
        title = f"{title_prefix} - {title}"

    plt.title(title)
    plt.legend()
    plt.grid(True)

    accuracy_filename = (
        f"{prefix}_accuracy_curve.png"
        if prefix
        else "accuracy_curve.png"
    )

    accuracy_path = save_path / accuracy_filename

    plt.savefig(
        accuracy_path,
        bbox_inches="tight",
        dpi=300,
    )

    plt.close()


def plot_learning_rate_history(
    history: dict,
    save_path: Path,
    filename: str = "learning_rate_curve.png",
) -> None:
    """
    Plot learning rate history.

    Supports one or multiple optimizer parameter groups.
    """

    learning_rates = history.get(
        "learning_rates",
        []
    )

    if not learning_rates:
        print("No learning-rate history available.")
        return

    learning_rates = np.array(learning_rates)

    epochs = range(
        1,
        len(learning_rates) + 1
    )

    plt.figure(figsize=(10, 6))

    if learning_rates.ndim == 1:

        plt.plot(
            epochs,
            learning_rates,
            label="Learning Rate",
        )

    else:

        num_groups = learning_rates.shape[1]

        for group_index in range(num_groups):

            plt.plot(
                epochs,
                learning_rates[:, group_index],
                label=f"Parameter Group {group_index + 1}",
            )

    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")

    plt.title("Learning Rate History")

    plt.yscale("log")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        save_path / filename,
        bbox_inches="tight",
        dpi=300,
    )

    plt.close()


def plot_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
) -> None:
    """
    Create and save a confusion matrix.
    """

    matrix = confusion_matrix(
        labels,
        predictions,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    display.plot(
        ax=ax,
        xticks_rotation=45,
    )

    plt.title("Confusion Matrix")

    plt.savefig(
        save_path,
        bbox_inches="tight",
        dpi=300,
    )

    plt.close()


def collect_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[torch.Tensor]]:
    """
    Collect predictions, labels, and original images.

    Used for prediction visualizations.
    """

    model.eval()

    all_predictions = []
    all_labels = []
    all_images = []

    with torch.inference_mode():

        for images, labels in dataloader:

            images = images.to(
                device,
                non_blocking=True
            )

            outputs = model(images)

            predictions = outputs.argmax(
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

            # Store images on CPU
            all_images.extend(
                images.cpu()
            )

    return (
        np.array(all_predictions),
        np.array(all_labels),
        all_images,
    )


def visualize_predictions(
    images: list[torch.Tensor],
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
    correct: bool,
    num_images: int = 16,
) -> None:
    """
    Visualize correctly classified or incorrectly classified images.
    """

    if correct:

        indices = np.where(
            predictions == labels
        )[0]

        title = "Correct Predictions"

    else:

        indices = np.where(
            predictions != labels
        )[0]

        title = "Misclassified Predictions"

    # Limit number of displayed images
    num_images = min(
        num_images,
        len(indices),
    )

    if num_images == 0:

        print(
            f"No images available for: {title}"
        )

        return

    # Select evenly distributed examples
    selected_indices = indices[:num_images]

    rows = int(
        np.ceil(num_images / 4)
    )

    cols = min(
        4,
        num_images,
    )

    plt.figure(
        figsize=(14, 3 * rows)
    )

    for plot_index, image_index in enumerate(
        selected_indices
    ):

        plt.subplot(
            rows,
            cols,
            plot_index + 1,
        )

        image = denormalize_image(
            images[image_index]
        )

        plt.imshow(
            image,
            interpolation="nearest",
        )

        true_label = class_names[
            labels[image_index]
        ]

        predicted_label = class_names[
            predictions[image_index]
        ]

        if correct:

            plt.title(
                f"True: {true_label}\n"
                f"Pred: {predicted_label}"
            )

        else:

            plt.title(
                f"True: {true_label}\n"
                f"Pred: {predicted_label}"
            )

        plt.axis("off")

    plt.suptitle(
        title,
        fontsize=16,
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        bbox_inches="tight",
        dpi=300,
    )

    plt.close()

    print(
        f"{title} visualization saved to: "
        f"{save_path}"
    )
