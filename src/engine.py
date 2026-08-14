from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


class EarlyStopping:
    """
    Early stopping utility.

    Stops training when validation loss does not improve
    for a specified number of epochs.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0
    ) -> None:

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def __call__(self, validation_loss: float) -> bool:
        """
        Check whether training should stop.
        """

        if validation_loss < self.best_loss - self.min_delta:

            self.best_loss = validation_loss
            self.counter = 0

        else:

            self.counter += 1

            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def set_batchnorm_eval(model: nn.Module) -> None:
    """
    Set all BatchNorm layers to evaluation mode.

    Useful during Stage 1 when the pretrained backbone
    is frozen.
    """

    for module in model.modules():

        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    freeze_batchnorm: bool = False,
) -> tuple[float, float]:
    """
    Train the model for one epoch.

    Returns:
        Tuple containing:
        - average training loss
        - training accuracy
    """

    model.train()

    # Keep pretrained BatchNorm statistics frozen when needed.
    if freeze_batchnorm:
        set_batchnorm_eval(model)

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in dataloader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        # Clear old gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        # Statistics
        running_loss += (
            loss.item() * images.size(0)
        )

        predictions = outputs.argmax(
            dim=1
        )

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

    epoch_loss = (
        running_loss / total_samples
    )

    epoch_accuracy = (
        correct_predictions / total_samples
    )

    return epoch_loss, epoch_accuracy


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate the model for one epoch.

    Returns:
        Tuple containing:
        - average validation loss
        - validation accuracy
    """

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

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

            running_loss += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    epoch_loss = (
        running_loss / total_samples
    )

    epoch_accuracy = (
        correct_predictions / total_samples
    )

    return epoch_loss, epoch_accuracy


def get_current_learning_rates(
    optimizer: Optimizer
) -> list[float]:
    """
    Return the current learning rate for every
    optimizer parameter group.
    """

    return [
        param_group["lr"]
        for param_group in optimizer.param_groups
    ]


def save_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    validation_loss: float,
    checkpoint_path: Path,
) -> None:
    """
    Save a model checkpoint.
    """

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_loss": validation_loss,
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[object],
    device: torch.device,
    num_epochs: int,
    checkpoint_path: Path,
    early_stopping_patience: int = 5,
    early_stopping_min_delta: float = 0.0,
    freeze_batchnorm: bool = False,
) -> dict:
    """
    Train and validate a model.

    Saves the best model based on validation loss.

    Returns:
        Training history dictionary.
    """

    early_stopping = EarlyStopping(
        patience=early_stopping_patience,
        min_delta=early_stopping_min_delta,
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rates": [],
    }

    best_val_loss = float("inf")

    for epoch in range(num_epochs):

        train_loss, train_accuracy = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            freeze_batchnorm=freeze_batchnorm,
        )

        val_loss, val_accuracy = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        # Store metrics
        history["train_loss"].append(
            train_loss
        )

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_accuracy"].append(
            val_accuracy
        )

        current_lrs = get_current_learning_rates(
            optimizer
        )

        history["learning_rates"].append(
            current_lrs
        )

        # Update learning rate scheduler
        if scheduler is not None:
            scheduler.step(val_loss)

        # Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_loss=val_loss,
                checkpoint_path=checkpoint_path,
            )

            print(
                "✓ Best model saved "
                f"(Validation Loss: {val_loss:.4f})"
            )

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"LR: {current_lrs}"
        )

        # Early stopping
        if early_stopping(val_loss):

            print(
                f"\nEarly stopping triggered "
                f"at epoch {epoch + 1}."
            )

            break

    return history