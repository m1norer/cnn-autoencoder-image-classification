import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from augmentation.advanced_aug import get_train_transform  # noqa: E402
from models.transfer_models import build_model, make_optimizer  # noqa: E402
from training.dataset import get_dataloaders  # noqa: E402
from training.engine import fit  # noqa: E402

CHECKPOINTS = ROOT / "checkpoints"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet18", "mobilenet_v2"], required=True)
    parser.add_argument("--mode", choices=["feature_extraction", "finetune"], required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--aug", choices=["none", "baseline", "advanced"], default="none")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--out-dir", default="transfer",
                        help="Підпапка в results/ для JSON з результатами")
    parser.add_argument("--save-as", default=None,
                        help="Ім'я файлу в checkpoints/, наприклад transfer_best.pth")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.name is None:
        if args.mode == "feature_extraction":
            args.name = f"{args.model}_fe_h{args.head_lr:g}"
        else:
            args.name = f"{args.model}_ft_b{args.backbone_lr:g}_h{args.head_lr:g}"
    print(f"Експеримент: {args.name} | пристрій: {device}")

    train_loader, val_loader, test_loader, classes = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.workers,
        train_transform=get_train_transform(args.aug),
    )

    model = build_model(args.model, num_classes=len(classes), mode=args.mode,
                        dropout=args.dropout).to(device)
    optimizer = make_optimizer(model, args.backbone_lr, args.head_lr, args.weight_decay)

    ckpt_path = None
    if args.save_as:
        CHECKPOINTS.mkdir(exist_ok=True)
        ckpt_path = CHECKPOINTS / args.save_as

    history, metrics = fit(
        model, train_loader, val_loader, test_loader, optimizer, device,
        epochs=args.epochs, patience=args.patience,
        label_smoothing=args.label_smoothing,
        checkpoint_path=ckpt_path, classes=classes,
    )
    metrics["params"] = sum(p.numel() for p in model.parameters())
    metrics["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)

    results_dir = ROOT / "results" / args.out_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / f"{args.name}.json", "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "metrics": metrics, "history": history},
                  f, indent=2, ensure_ascii=False)

    print("\n=== Підсумок ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()