import torch
import torch.nn as nn
from torchvision import models


def build_model(name, num_classes=6, mode="finetune", dropout=0.3):
    """Створює pretrained модель з новим класифікатором.

    mode="feature_extraction": навчається лише новий класифікатор.
    mode="finetune": навчається вся модель.
    """
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    elif name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    else:
        raise ValueError(f"Невідома модель: {name}")

    model.backbone_frozen = False
    if mode == "feature_extraction":
        head_ids = {id(p) for p in get_head(model).parameters()}
        for p in model.parameters():
            if id(p) not in head_ids:
                p.requires_grad = False
        model.backbone_frozen = True
    elif mode != "finetune":
        raise ValueError(f"Невідомий режим: {mode}")
    return model


def get_head(model):
    """Останній (новий) класифікатор моделі."""
    return model.fc if hasattr(model, "fc") else model.classifier


def split_params(model):
    """Розділяє параметри на backbone (pretrained) і head (новий шар)."""
    head_params = list(get_head(model).parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return backbone_params, head_params


def make_optimizer(model, backbone_lr, head_lr, weight_decay=1e-4):
    """AdamW з різним learning rate для backbone та head."""
    backbone_params, head_params = split_params(model)
    groups = [{"params": head_params, "lr": head_lr}]
    if not model.backbone_frozen:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def set_train_mode(model, training):
    """model.train/eval; заморожений backbone завжди в eval (стабільний BatchNorm)."""
    model.train(training)
    if getattr(model, "backbone_frozen", False):
        head = get_head(model)
        for child in model.children():
            if child is not head:
                child.eval()


if __name__ == "__main__":
    for name in ("resnet18", "mobilenet_v2"):
        for mode in ("feature_extraction", "finetune"):
            m = build_model(name, mode=mode)
            total = sum(p.numel() for p in m.parameters())
            trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
            print(f"{name:13s} {mode:19s} всього {total:,} | навчається {trainable:,}")