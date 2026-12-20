import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from torchvision import transforms  # noqa: E402

from training.dataset import IMG_SIZE, MEAN, STD  # noqa: E402


def get_train_transform(kind="none"):
    """none: лише resize; baseline: проста аугментація; advanced: сильна."""
    normalize = transforms.Normalize(MEAN, STD)

    if kind == "none":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            normalize,
        ])
    if kind == "baseline":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            normalize,
        ])
    if kind == "advanced":
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.3, hue=0.05),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    raise ValueError(f"Невідомий тип аугментації: {kind}")


if __name__ == "__main__":
    # Зберігає приклади аугментацій для звіту
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image

    from training.dataset import TRAIN_DIR

    path = sorted((TRAIN_DIR / "glacier").glob("*.jpg"))[0]
    img = Image.open(path).convert("RGB")
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    fig, axes = plt.subplots(3, 5, figsize=(12, 7.5))
    for row, kind in enumerate(["none", "baseline", "advanced"]):
        tf = get_train_transform(kind)
        for col in range(5):
            x = (tf(img) * std + mean).clamp(0, 1)
            axes[row][col].imshow(x.permute(1, 2, 0))
            axes[row][col].axis("off")
        axes[row][0].set_title(kind, loc="left", fontsize=12)
    fig.tight_layout()

    out = ROOT / "results" / "augmentation"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "augmentation_examples.png", dpi=120)
    print("Збережено:", out / "augmentation_examples.png")