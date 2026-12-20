from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "data" / "seg_train" / "seg_train"
TEST_DIR = ROOT / "data" / "seg_test" / "seg_test"

IMG_SIZE = 128
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_dataloaders(batch_size=32, val_ratio=0.15, seed=42,
                    num_workers=0, train_transform=None):
    eval_tf = get_eval_transform()
    train_tf = train_transform or eval_tf

    # Два об'єкти на одні й ті самі файли: різні transform для train та val
    train_full = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_full = datasets.ImageFolder(TRAIN_DIR, transform=eval_tf)

    # Фіксований seed, щоб розбиття було однаковим при кожному запуску
    n = len(train_full)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen).tolist()
    n_val = int(n * val_ratio)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)
    test_set = datasets.ImageFolder(TEST_DIR, transform=eval_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader, train_full.classes


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    print("Класи:", classes)
    print("Train:", len(train_loader.dataset))
    print("Val:  ", len(val_loader.dataset))
    print("Test: ", len(test_loader.dataset))
    images, labels = next(iter(train_loader))
    print("Батч зображень:", images.shape)
    print("Батч міток:", labels.shape)