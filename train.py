import argparse
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from data import load_config, get_dataloaders
from model import MNISTClassifier


def _evaluate(model: nn.Module, loader: torch.utils.data.DataLoader,
              criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train(config_path: str) -> None:
    config = load_config(config_path)
    torch.manual_seed(config["training"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_dataloaders(config)

    model = MNISTClassifier(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    os.makedirs(config["paths"]["outputs"], exist_ok=True)

    epochs = config["training"]["epochs"]
    train_losses: list[float] = []
    val_losses: list[float] = []
    val_accs: list[float] = []
    test_losses: list[float] = []
    test_accs: list[float] = []
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        test_loss, test_acc = _evaluate(model, test_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config["paths"]["checkpoint"])

    _save_plot(config, epochs, train_losses, val_losses, val_accs, test_losses, test_accs)
    _write_results(config, epochs, train_losses, val_losses, val_accs, test_losses, test_accs, best_val_acc)
    print(f"\nBest Val Acc: {best_val_acc*100:.2f}% | Checkpoint: {config['paths']['checkpoint']}")


def _save_plot(config: dict, epochs: int,
               train_losses: list[float], val_losses: list[float], val_accs: list[float],
               test_losses: list[float], test_accs: list[float]) -> None:
    xs = range(1, epochs + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(xs, train_losses, marker="o", label="Train Loss")
    ax1.plot(xs, val_losses, marker="o", label="Val Loss")
    ax1.plot(xs, test_losses, marker="o", label="Test Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves")
    ax1.legend()

    ax2.plot(xs, val_accs, marker="o", label="Val Accuracy")
    ax2.plot(xs, test_accs, marker="o", label="Test Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curves")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(config["paths"]["plot"])
    print(f"Plot saved to {config['paths']['plot']}")


def _write_results(config: dict, epochs: int,
                   train_losses: list[float], val_losses: list[float], val_accs: list[float],
                   test_losses: list[float], test_accs: list[float], best_val_acc: float) -> None:
    rows = ["# Training Results\n\n",
            "| Epoch | Train Loss | Val Loss | Val Acc | Test Loss | Test Acc |\n",
            "|-------|-----------|----------|---------|-----------|----------|\n"]
    for i in range(epochs):
        rows.append(
            f"| {i+1} | {train_losses[i]:.4f} | {val_losses[i]:.4f} | "
            f"{val_accs[i]*100:.2f}% | {test_losses[i]:.4f} | {test_accs[i]*100:.2f}% |\n"
        )
    rows.append(f"\n**Best Validation Accuracy:** {best_val_acc*100:.2f}%\n")
    with open(config["paths"]["results"], "w") as f:
        f.writelines(rows)
    print(f"Results saved to {config['paths']['results']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    train(args.config)
