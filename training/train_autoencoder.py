import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.autoencoder import ConvAutoencoder  # noqa: E402
from training.ae_data import get_ae_loaders  # noqa: E402

CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results" / "autoencoder"


def add_noise(x, std):
    if std <= 0:
        return x
    return (x + torch.randn_like(x) * std).clamp(0, 1)


def run_epoch(model, loader, device, noise, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.MSELoss()
    total, n = 0.0, 0
    desc = "train" if training else "eval "
    with torch.set_grad_enabled(training):
        for images, _ in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            noisy = add_noise(images, noise)
            recon = model(noisy)
            loss = criterion(recon, images)  # ціль завжди чиста картинка
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * images.size(0)
            n += images.size(0)
    return total / n


def save_reconstructions(model, loader, device, noise, path):
    model.eval()
    images, _ = next(iter(loader))
    images = images[:8].to(device)
    noisy = add_noise(images, noise)
    with torch.no_grad():
        recon = model(noisy)
    rows = [("Оригінал", images), ("Вхід", noisy), ("Відновлено", recon)]
    fig, axes = plt.subplots(3, 8, figsize=(16, 6.5))
    for r, (title, batch) in enumerate(rows):
        for c in range(8):
            axes[r][c].imshow(batch[c].cpu().permute(1, 2, 0).clamp(0, 1))
            axes[r][c].axis("off")
        axes[r][0].set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="ae_plain")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--latent", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Автоенкодер: {args.name} | шум {args.noise} | пристрій: {device}")

    train_loader, val_loader, test_loader, _ = get_ae_loaders(
        args.batch_size, num_workers=args.workers
    )
    model = ConvAutoencoder(args.latent).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    history = {"train_mse": [], "val_mse": []}
    best_val, best_epoch, best_state, no_improve = float("inf"), 0, None, 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, device, args.noise, optimizer)
        va = run_epoch(model, val_loader, device, args.noise)
        scheduler.step(va)
        history["train_mse"].append(tr)
        history["val_mse"].append(va)
        print(f"Epoch {epoch:02d}/{args.epochs} | train MSE {tr:.5f} | val MSE {va:.5f}")

        if va < best_val:
            best_val, best_epoch, no_improve = va, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping на епосі {epoch}")
                break

    train_time = time.time() - start
    model.load_state_dict(best_state)
    test_mse = run_epoch(model, test_loader, device, args.noise)

    torch.save({"model_state_dict": best_state, "latent_dim": args.latent,
                "noise": args.noise, "epoch": best_epoch},
               CHECKPOINTS / f"{args.name}.pth")

    metrics = {
        "name": args.name,
        "noise": args.noise,
        "latent_dim": args.latent,
        "epochs_run": len(history["train_mse"]),
        "best_epoch": best_epoch,
        "val_mse": best_val,
        "test_mse": test_mse,
        "params": sum(p.numel() for p in model.parameters()),
        "model_size_mb": sum(v.numel() * v.element_size() for v in best_state.values()) / 1e6,
        "train_time_sec": train_time,
    }
    with open(RESULTS / f"{args.name}.json", "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "metrics": metrics, "history": history},
                  f, indent=2, ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train_mse"], label="Train")
    ax.plot(history["val_mse"], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title(f"Autoencoder loss: {args.name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{args.name}_loss.png", dpi=150)
    plt.close(fig)

    save_reconstructions(model, val_loader, device, args.noise,
                         RESULTS / f"{args.name}_reconstructions.png")

    print("\n=== Підсумок ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()