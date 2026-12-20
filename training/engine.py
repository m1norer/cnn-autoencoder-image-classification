import time

import torch
import torch.nn as nn
from tqdm import tqdm

from models.transfer_models import set_train_mode


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Одна епоха. Якщо передано optimizer, то навчання, інакше оцінювання."""
    training = optimizer is not None
    set_train_mode(model, training)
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


def fit(model, train_loader, val_loader, test_loader, optimizer, device,
        epochs=10, patience=3, label_smoothing=0.0,
        checkpoint_path=None, classes=None, verbose=True):
    """Навчання з early stopping. Повертає (history, metrics)."""
    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()  # для val/test завжди чистий loss
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_state, best_val_loss = None, float("inf")
    best_epoch, best_val_acc, no_improve = 0, 0.0, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        tl, ta = run_epoch(model, train_loader, train_criterion, device, optimizer)
        vl, va = run_epoch(model, val_loader, eval_criterion, device)
        scheduler.step(vl)

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)
        if verbose:
            print(f"Epoch {epoch:02d}/{epochs} | train loss {tl:.4f} acc {ta:.4f} "
                  f"| val loss {vl:.4f} acc {va:.4f}")

        if vl < best_val_loss:
            best_val_loss, best_epoch, best_val_acc, no_improve = vl, epoch, va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"Early stopping на епосі {epoch}")
                break

    train_time = time.time() - start

    model.load_state_dict(best_state)
    test_loss, test_acc = run_epoch(model, test_loader, eval_criterion, device)
    size_mb = sum(v.numel() * v.element_size() for v in best_state.values()) / 1e6

    if checkpoint_path is not None:
        torch.save({"model_state_dict": best_state, "classes": classes,
                    "epoch": best_epoch, "val_acc": best_val_acc}, checkpoint_path)

    metrics = {
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "model_size_mb": size_mb,
        "train_time_sec": train_time,
    }
    return history, metrics