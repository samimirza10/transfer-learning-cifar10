import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    # Improve reproducibility where practical
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Automatically detect the best available device.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    return device


def create_directories(*directories: Path) -> None:
    """
    Create directories if they do not already exist.
    """
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def count_parameters(
    model: torch.nn.Module,
    trainable_only: bool = False
) -> int:
    """
    Count model parameters.

    Args:
        model: PyTorch model.
        trainable_only: If True, count only parameters with
            requires_grad=True.

    Returns:
        Total number of parameters.
    """
    if trainable_only:
        return sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def print_parameter_summary(model: torch.nn.Module) -> None:
    """
    Print total and trainable parameter counts.
    """
    total_params = count_parameters(model)
    trainable_params = count_parameters(
        model,
        trainable_only=True
    )

    frozen_params = total_params - trainable_params

    print("\nModel Parameter Summary")
    print("-" * 40)
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters:    {frozen_params:,}")
    print("-" * 40)
    
def print_model_summary(
    model: torch.nn.Module,
    input_size: tuple
) -> None:
    """
    Print a detailed model summary using torchinfo.
    """
    from torchinfo import summary

    summary(
        model,
        input_size=input_size,
        col_names=[
            "input_size",
            "output_size",
            "num_params",
            "trainable",
        ],
        depth=3,
    )