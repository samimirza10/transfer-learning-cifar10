from typing import Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import Config


def get_transforms(config: Config):
    """
    Create training and evaluation transforms.

    Training data uses augmentation.
    Validation and test data use deterministic preprocessing.
    """

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((config.image_size, config.image_size)),

        transforms.RandomHorizontalFlip(),

        transforms.RandomCrop(
            config.image_size,
            padding=4
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=imagenet_mean,
            std=imagenet_std
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(
            (config.image_size, config.image_size)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=imagenet_mean,
            std=imagenet_std
        ),
    ])

    return train_transform, eval_transform


def get_dataloaders(
    config: Config
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders.
    """

    train_transform, eval_transform = get_transforms(config)

    # Create two versions of the training dataset.
    # They contain the same images but use different transforms.
    train_dataset_full = datasets.CIFAR10(
        root=config.data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )

    val_dataset_full = datasets.CIFAR10(
        root=config.data_dir,
        train=True,
        download=False,
        transform=eval_transform,
    )

    test_dataset = datasets.CIFAR10(
        root=config.data_dir,
        train=False,
        download=True,
        transform=eval_transform,
    )

    # Reproducible train/validation split
    num_samples = len(train_dataset_full)

    num_val_samples = int(
        config.validation_split * num_samples
    )

    generator = torch.Generator().manual_seed(
        config.seed
    )

    indices = torch.randperm(
        num_samples,
        generator=generator
    ).tolist()

    val_indices = indices[:num_val_samples]
    train_indices = indices[num_val_samples:]

    # Apply train transforms only to training samples
    train_dataset = Subset(
        train_dataset_full,
        train_indices
    )

    # Apply evaluation transforms to validation samples
    val_dataset = Subset(
        val_dataset_full,
        val_indices
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print("\nDataset Summary")
    print("-" * 40)
    print(f"Training samples:   {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Test samples:       {len(test_dataset):,}")
    print("-" * 40)

    return train_loader, val_loader, test_loader