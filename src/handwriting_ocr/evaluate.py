import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from config import (
    BATCH_SIZE,
    MAPPING_FILE,
    MODEL_FILE,
    REPORTS_DIR,
    TEST_FILE,
)
from dataset import EMNISTDataset, load_emnist_csv
from model import CharacterCNN


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device('cpu')


def evaluate_model(
        model: nn.Module,
        data_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    all_true_labels = []
    all_predictions = []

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

            all_true_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    average_loss = total_loss / total_examples
    accuracy = total_correct / total_examples

    return (
        average_loss,
        accuracy,
        np.array(all_true_labels),
        np.array(all_predictions),
    )


def create_class_report(
        true_labels: np.ndarray,
        predicted_labels: np.ndarray
) -> None:
    mapping = pd.read_csv(MAPPING_FILE, dtype={"char": str})

    mapping = mapping.sort_values("label")

    class_labels = mapping["label"].to_numpy()
    class_names = mapping["char"].tolist()

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=class_labels
    )

    class_totals = matrix.sum(axis=1)
    class_correct = np.diag(matrix)

    class_accuracy = np.divide(
        class_correct,
        class_totals,
        out=np.zeros_like(
            class_correct,
            dtype=np.float64
        ),
        where=class_totals != 0
    )

    report = pd.DataFrame(
        {
            "label": class_labels,
            "character": class_names,
            "correct": class_correct,
            "total": class_totals,
            "accuracy_percent": class_accuracy * 100,
        }
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_file = REPORTS_DIR / "per_class_accuracy.csv"

    report.to_csv(
        report_file,
        index=False,
    )

    print("\nКлассы с самой низкой точностью:")

    worst_classes = report.nsmallest(
        10,
        "accuracy_percent",
    )

    for row in worst_classes.itertuples():
        print(
            f"Класс {row.label} "
            f"({row.character}): "
            f"{row.correct}/{row.total}, "
            f"accuracy = {row.accuracy_percent:.2f}%"
        )

    macro_accuracy = class_accuracy.mean()

    print(
        "\nСредняя accuracy по классам: "
        f"{macro_accuracy * 100:.2f}%"
    )

    normalized_matrix = np.divide(
        matrix,
        class_totals[:, np.newaxis],
        out=np.zeros_like(
            matrix,
            dtype=np.float64,
        ),
        where=class_totals[:, np.newaxis] != 0,
    )

    figure, axis = plt.subplots(
        figsize=(18, 18),
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=normalized_matrix,
        display_labels=class_names,
    )

    display.plot(
        ax=axis,
        cmap="Blues",
        include_values=False,
        colorbar=True,
        xticks_rotation=90,
    )

    axis.set_title(
        "Нормализованная матрица ошибок"
    )

    axis.set_xlabel(
        "Предсказанный символ"
    )

    axis.set_ylabel(
        "Правильный символ"
    )

    figure.tight_layout()

    matrix_file = REPORTS_DIR / "confusion_matrix.png"

    figure.savefig(
        matrix_file,
        dpi=200,
    )

    plt.close(figure)

    print(f"\nОтчёт сохранён: {report_file}")
    print(f"Матрица ошибок сохранена: {matrix_file}")


def main() -> None:
    device = get_device()

    test_images, test_labels = load_emnist_csv([TEST_FILE])

    test_dataset = EMNISTDataset(
        images=test_images,
        labels=test_labels,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=device,
        weights_only=True,
    )

    model = CharacterCNN(
        num_classes=checkpoint["num_classes"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    (test_loss,
     test_accuracy,
     true_labels,
     predicted_labels) = evaluate_model(
        model=model,
        data_loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print(f"Загружена модель после эпохи: {checkpoint['epoch']}")
    print(
        "Validation accuracy при сохранении: "
        f"{checkpoint['validation_accuracy'] * 100:.2f}%"
    )
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    create_class_report(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
    )


if __name__ == "__main__":
    main()
