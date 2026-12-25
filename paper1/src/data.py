"""Official MNIST 0/1 loading, PCA-64 compression, and optional paper augmentations."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from torchvision import datasets, transforms


def load_mnist01_pca(data_dir: str = "data/mnist", n_components: int = 64):
    """Load official MNIST 0/1 (12,665 train / 2,115 test), normalize [0,1], fit PCA on train only."""
    raw_train = datasets.MNIST(root=data_dir, train=True, download=False)
    raw_test = datasets.MNIST(root=data_dir, train=False, download=False)

    tr_mask = (raw_train.targets == 0) | (raw_train.targets == 1)
    te_mask = (raw_test.targets == 0) | (raw_test.targets == 1)

    x_train_img = raw_train.data[tr_mask].float() / 255.0  # (12665, 28, 28)
    y_train = raw_train.targets[tr_mask].long()
    x_test_img = raw_test.data[te_mask].float() / 255.0    # (2115, 28, 28)
    y_test = raw_test.targets[te_mask].long()

    x_train_flat = x_train_img.view(len(x_train_img), -1).numpy()
    x_test_flat = x_test_img.view(len(x_test_img), -1).numpy()

    pca = PCA(n_components=n_components, random_state=42)
    x_train_pca = pca.fit_transform(x_train_flat).astype(np.float32)
    x_test_pca = pca.transform(x_test_flat).astype(np.float32)
    var_retained = float(pca.explained_variance_ratio_.sum())

    print(
        f"MNIST 0/1 loaded: {len(y_train)} train ({int((y_train == 0).sum())} zeros, {int((y_train == 1).sum())} ones) | "
        f"{len(y_test)} test ({int((y_test == 0).sum())} zeros, {int((y_test == 1).sum())} ones)"
    )
    print(f"PCA({n_components}) variance retained: {var_retained * 100:.2f}%")
    print(
        f"PCA feature range on train: [{x_train_pca.min():.2f}, {x_train_pca.max():.2f}] | "
        f"std per component mean: {x_train_pca.std(axis=0).mean():.3f}"
    )

    return {
        "x_train_img": x_train_img,
        "y_train": y_train,
        "x_test_img": x_test_img,
        "y_test": y_test,
        "x_train_pca": torch.from_numpy(x_train_pca),
        "x_test_pca": torch.from_numpy(x_test_pca),
        "pca_mean": torch.from_numpy(pca.mean_.astype(np.float32)),        # (784,)
        "pca_components": torch.from_numpy(pca.components_.astype(np.float32)),  # (64, 784)
        "var_retained": var_retained,
    }


def make_paper_augment():
    """Paper Section IV-A3 augmentations (before PCA projection)."""
    return transforms.Compose(
        [
            transforms.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ]
    )
