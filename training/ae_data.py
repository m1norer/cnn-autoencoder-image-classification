import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.dataset import IMG_SIZE, TEST_DIR, TRAIN_DIR  # noqa: E402


def get_ae_loaders(batch_size=32, val_ratio=0.15, seed=42, num_workers=0):
    """Зображення в діапазоні [0, 1] без нормалізації.
    Розбиття train/val таке саме, як для класифікаторів (той самий seed)."""
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    full = datasets.ImageFolder(TRAIN_DIR, transform=tf)
    n = len(full)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen).tolist()
    n_val = int(n * val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    test_set = datasets.ImageFolder(TEST_DIR, transform=tf)
    train_loader = DataLoader(Subset(full, train_idx), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(Subset(full, val_idx), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, full.classes