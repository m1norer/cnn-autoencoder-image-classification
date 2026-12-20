import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # зберігаємо графіки у файл, без вікон
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.custom_cnn import CustomCNN  # noqa: E402
from training.dataset import get_dataloaders  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "baseline_best.pth"
RESULTS = ROOT / "results"


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Одна епоха. Якщо передано optimizer, то навчання, інакше оцінювання."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    desc = "train" if training else "eval "
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Пристрій:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader, val_loader, test_loader, classes = get_dataloaders(
        batch_size=args.batch_size
    )

    model = CustomCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    CHECKPOINT.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_epoch, best_val_acc, no_improve = 0, 0.0, 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | lr {lr:.6f}"
        )

        # Зберігаємо найкращу модель (за val loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch, best_val_acc, no_improve = epoch, val_acc, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                },
                CHECKPOINT,
            )
            print("  -> збережено найкращу модель")
        else:
            no_improve += 1

        # Early stopping: не раніше за min-epochs
        if epoch >= args.min_epochs and no_improve >= args.patience:
            print(f"Early stopping на епосі {epoch}")
            break

    train_time = time.time() - start

    # Фінальна оцінка найкращої моделі на тестовій вибірці
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = run_epoch(model, test_loader, criterion, device)

    metrics = {
        "model": "CustomCNN (baseline)",
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "params": sum(p.numel() for p in model.parameters()),
        "model_size_mb": CHECKPOINT.stat().st_size / 1e6,
        "train_time_sec": train_time,
    }
    with open(RESULTS / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(RESULTS / "baseline_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    plot_curves(history, RESULTS / "baseline_learning_curves.png")

    print("\n=== Підсумок ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()