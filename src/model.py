import torch.nn as nn
from torchvision.models import (
    ResNet18_Weights,
    resnet18,
)

from config import Config


def create_model(config: Config) -> nn.Module:
    """
    Create a ResNet-18 model with an optional ImageNet-pretrained backbone
    and replace the final classification layer for CIFAR-10.
    """

    weights = (
        ResNet18_Weights.IMAGENET1K_V1
        if config.pretrained
        else None
    )

    model = resnet18(weights=weights)

    # Get the number of input features to the original classifier
    num_features = model.fc.in_features

    # Replace ImageNet's 1000-class classifier with a CIFAR-10 classifier
    model.fc = nn.Linear(
        num_features,
        config.num_classes
    )

    return model


def freeze_backbone(model: nn.Module) -> None:
    """
    Freeze all model parameters except the classification head.
    Used for Stage 1: feature extraction / linear probing.
    """

    for parameter in model.parameters():
        parameter.requires_grad = False

    # Ensure classifier parameters remain trainable
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def unfreeze_layer4(model: nn.Module) -> None:
    """
    Unfreeze the final ResNet block and classification head.
    Used for Stage 2: progressive fine-tuning.
    """

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def get_trainable_parameters(model: nn.Module):
    """
    Return only parameters that require gradients.
    Useful for Stage 1 optimization.
    """

    return (
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def get_fine_tuning_parameter_groups(
    model: nn.Module,
    config: Config
):
    """
    Create optimizer parameter groups with differential learning rates.

    Layer4 receives a smaller learning rate because it contains
    pretrained parameters.

    The classification head receives a larger learning rate because
    it is newly initialized.
    """

    return [
        {
            "params": model.layer4.parameters(),
            "lr": config.stage2_backbone_lr,
        },
        {
            "params": model.fc.parameters(),
            "lr": config.stage2_classifier_lr,
        },
    ]