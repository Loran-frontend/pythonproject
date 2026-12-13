import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from config import (
    LEARNING_RATE,
    MODEL_FILE,
    NUM_CLASSES,
    NUM_EPOCHS,
    TRAIN_FILES,
)
from dataset import (
    create_data_loaders,
    load_emnist_csv,
    split_train_and_validation,
)
from model import CharacterCNN


def train_one_epoch(
        model: nn.Module,
        data_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        device: torch.Device
) -> tuple[float, float]:
    model.train()

    total_loss = 0
    total_correct = 0
    total_examples = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_examples += batch_size

    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples

    return average_loss, accuracy


def validate_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.inference_mode():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += (predictions == labels).sum().item()
            total_examples += batch_size
    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples

    return average_loss, accuracy


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device('cpu')


def main() -> None:
    device = get_device()

    print(f'Устройство: {device}')

    images, labels = load_emnist_csv(TRAIN_FILES)

    train_dataset, validation_dataset = split_train_and_validation(
        images=images, labels=labels)

    train_loader, validation_loader = create_data_loaders(
        train_dataset,
        validation_dataset,
    )

    model = CharacterCNN()
    model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_validation_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_accuracy = train_one_epoch(
            model=model,
            device=device,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion
        )

        validation_loss, validation_accuracy = validate_one_epoch(
            model=model,
            data_loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Эпоха {epoch}/{NUM_EPOCHS} | "
            f"train_loss: {train_loss:.4f} | "
            f"train_accuracy: {train_accuracy * 100:.2f}% | "
            f"validation_loss: {validation_loss:.4f} | "
            f"validation_accuracy: {validation_accuracy * 100:.2f}%"
        )

        if validation_loss <= best_validation_loss:
            best_validation_loss = validation_loss

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "num_classes": NUM_CLASSES,
            }

            torch.save(checkpoint, MODEL_FILE)

            print(f"Сохранена лучшая модель: {MODEL_FILE}")


if __name__ == "__main__":
    main()
