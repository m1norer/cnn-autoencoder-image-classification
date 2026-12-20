import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.dataset import get_dataloaders  # noqa: E402
from training.ensemble import MEMBERS, load_member, predict_probs  # noqa: E402

RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_row(group, name, m):
    return {
        "group": group,
        "experiment": name,
        "val_acc": m["val_acc"] * 100,
        "test_acc": m["test_acc"] * 100,
        "size_mb": m["model_size_mb"],
        "train_time_min": m["train_time_sec"] / 60,
        "epochs": m["epochs_run"],
        "params_m": m["params"] / 1e6,
    }


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def build_table():
    rows = []
    baseline = read(RESULTS / "baseline_metrics.json")
    rows.append(make_row("Baseline CNN", "baseline_cnn", baseline))

    for group, folder in [("Transfer learning", "transfer"),
                          ("Augmentation", "augmentation"),
                          ("Regularization", "regularization"),
                          ("Final models", "final")]:
        for path in sorted((RESULTS / folder).glob("*.json")):
            rows.append(make_row(group, path.stem, read(path)["metrics"]))

    # Ансамблі: розмір і час = сума по учасниках
    info = {
        "resnet18": read(RESULTS / "final" / "resnet18_best_reg.json")["metrics"],
        "mobilenet_v2": read(RESULTS / "final" / "mobilenet_best_reg.json")["metrics"],
        "custom_cnn": baseline,
    }
    for e in read(RESULTS / "ensemble" / "ensemble_results.json"):
        if len(e["members"]) < 2:
            continue
        parts = [info[x] for x in e["members"]]
        rows.append({
            "group": "Ensemble",
            "experiment": " + ".join(e["members"]),
            "val_acc": e["val_acc"] * 100,
            "test_acc": e["test_acc"] * 100,
            "size_mb": sum(p["model_size_mb"] for p in parts),
            "train_time_min": sum(p["train_time_sec"] for p in parts) / 60,
            "epochs": None,
            "params_m": sum(p["params"] for p in parts) / 1e6,
        })

    df = (pd.DataFrame(rows)
          .sort_values(["val_acc", "size_mb"], ascending=[False, True])
          .reset_index(drop=True))
    df = df.round({"val_acc": 2, "test_acc": 2, "size_mb": 1,
                   "train_time_min": 1, "params_m": 2})
    df["epochs"] = df["epochs"].astype("Int64")
    return df


def plot_tradeoff(df, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for group, sub in df.groupby("group"):
        ax.scatter(sub["size_mb"], sub["test_acc"], s=60, label=group)
    best = df.iloc[0]
    ax.annotate(f"Найкраща за val: {best['experiment']}",
                (best["size_mb"], best["test_acc"]),
                xytext=(-190, -35), textcoords="offset points",
                arrowprops=dict(arrowstyle="->"))
    ax.set_xscale("log")
    ax.set_xlabel("Розмір моделі, МБ (логарифмічна шкала)")
    ax.set_ylabel("Test accuracy, %")
    ax.set_title("Точність і розмір моделей")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_for_best(df):
    best = df.iloc[0]
    print(f"\nНайкраща за валідацією: {best['experiment']} "
          f"(val {best['val_acc']}%, test {best['test_acc']}%)")
    if best["group"] != "Ensemble":
        print("Найкраща модель не ансамбль: матрицю для неї треба рахувати окремо.")
        return

    members = best["experiment"].split(" + ")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, classes = get_dataloaders(batch_size=32)

    all_probs, labels = [], None
    for name in members:
        print("Обчислення для:", name)
        arch, ckpt = MEMBERS[name]
        model = load_member(arch, ckpt, len(classes), device)
        probs, labels = predict_probs(model, test_loader, device)
        all_probs.append(probs)
        del model
        torch.cuda.empty_cache()

    y_pred = torch.stack(all_probs).mean(0).argmax(1).numpy()
    y_true = labels.numpy()
    print(f"Перевірка: test accuracy = {(y_pred == y_true).mean() * 100:.2f}%")

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        RESULTS / "confusion_matrix_best.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=classes, yticklabels=classes)
    axes[0].set_title("Матриця помилок (кількість)")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=axes[1],
                xticklabels=classes, yticklabels=classes)
    axes[1].set_title("Матриця помилок (частка від справжнього класу)")
    for ax in axes:
        ax.set_xlabel("Передбачений клас")
        ax.set_ylabel("Справжній клас")
    fig.suptitle(f"{best['experiment']}, тестова вибірка", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    (RESULTS / "classification_report_best.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


def main():
    df = build_table()
    df.to_csv(RESULTS / "final_comparison.csv", index=False)
    (RESULTS / "final_comparison.md").write_text(to_markdown(df), encoding="utf-8")
    plot_tradeoff(df, RESULTS / "final_comparison.png")
    print(to_markdown(df))
    confusion_for_best(df)


if __name__ == "__main__":
    main()