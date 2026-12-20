import itertools
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.custom_cnn import CustomCNN  # noqa: E402
from models.transfer_models import build_model  # noqa: E402
from training.dataset import get_dataloaders  # noqa: E402

# назва -> (архітектура, файл у checkpoints/)
MEMBERS = {
    "resnet18": ("resnet18", "resnet18_best_reg.pth"),
    "mobilenet_v2": ("mobilenet_v2", "mobilenet_best_reg.pth"),
    "custom_cnn": ("custom_cnn", "baseline_best.pth"),
}


def load_member(arch, ckpt_name, num_classes, device):
    ckpt = torch.load(ROOT / "checkpoints" / ckpt_name,
                      map_location=device, weights_only=False)
    if arch == "custom_cnn":
        model = CustomCNN(num_classes=num_classes)
    else:
        model = build_model(arch, num_classes=num_classes, mode="finetune")
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def predict_probs(model, loader, device):
    probs, labels = [], []
    for images, y in loader:
        out = model(images.to(device))
        probs.append(F.softmax(out, dim=1).cpu())
        labels.append(y)
    return torch.cat(probs), torch.cat(labels)


def accuracy(probs, labels):
    return (probs.argmax(1) == labels).float().mean().item()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, test_loader, classes = get_dataloaders(batch_size=32)

    val_probs, test_probs = {}, {}
    for name, (arch, ckpt) in MEMBERS.items():
        print("Обчислення для:", name)
        model = load_member(arch, ckpt, len(classes), device)
        val_probs[name], val_labels = predict_probs(model, val_loader, device)
        test_probs[name], test_labels = predict_probs(model, test_loader, device)
        del model
        torch.cuda.empty_cache()

    # Усереднення ймовірностей для всіх комбінацій моделей
    rows = []
    names = list(MEMBERS)
    for k in range(1, len(names) + 1):
        for combo in itertools.combinations(names, k):
            v = torch.stack([val_probs[n] for n in combo]).mean(0)
            t = torch.stack([test_probs[n] for n in combo]).mean(0)
            rows.append({
                "members": list(combo),
                "val_acc": accuracy(v, val_labels),
                "test_acc": accuracy(t, test_labels),
            })
    rows.sort(key=lambda r: r["val_acc"], reverse=True)

    print("\n=== Ансамблі (сортування за val acc) ===")
    for r in rows:
        print(f"{' + '.join(r['members']):40s} "
              f"val {r['val_acc'] * 100:.2f}% | test {r['test_acc'] * 100:.2f}%")

    out_dir = ROOT / "results" / "ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ensemble_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()