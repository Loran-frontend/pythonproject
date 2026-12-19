import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from .config import (
    BATCH_SIZE,
    RANDOM_SEED,
    VALIDATION_FRACTION,
)

# класс данных


class EMNISTDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        if len(images) != len(labels):
            raise ValueError("Количество изображений и меток не совпадает")

        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = self.images[index]
        label = self.labels[index]

        image = torch.from_numpy(image)
        image = image.to(torch.float32)
        image = image.unsqueeze(0)
        image = image / 255.0

        label = torch.tensor(label, dtype=torch.long)

        return image, label

# функция для получения данных из файлов


def load_emnist_csv(files: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    if not files:
        raise ValueError("Список CSV файлов пустой")

    image_parts = []
    label_parts = []

    for file in files:
        file = Path(file)

        if not file.exists():
            raise FileNotFoundError(f"Файл не найден, файл: {file}")

        dataframe = pd.read_csv(file)

        labels = dataframe['label'].to_numpy(dtype=np.int64)

        images = dataframe.filter(regex=r"^pixel_").to_numpy(np.uint8)

        if images.shape[1] != 28 * 28:
            raise ValueError(f"В файле {file} найдено "
                             f"{images.shape[1]} пикселей вместо 784")

        images = images.reshape(-1, 28, 28)

        image_parts.append(images)
        label_parts.append(labels)

    all_images = np.concatenate(image_parts, axis=0)
    all_labels = np.concatenate(label_parts, axis=0)

    return all_images, all_labels

# функция для создания 2 наборов данных, для обучения и для проверки модели


def split_train_and_validation(images: np.ndarray,
                               labels: np.ndarray,
                               validation_fraction: float = VALIDATION_FRACTION,
                               random_seed: int = RANDOM_SEED,):
    if not 0 < validation_fraction < 1:
        raise ValueError("Валидационные данные должны быть от 0 до 1")

    full_dataset = EMNISTDataset(images, labels)

    indices = np.arange(len(full_dataset))

    train_indices, validation_indices = train_test_split(
        indices, test_size=validation_fraction, random_state=random_seed, shuffle=True, stratify=labels
    )

    train_dataset = Subset(full_dataset, train_indices.tolist())
    validation_dataset = Subset(full_dataset, validation_indices.tolist())

    return train_dataset, validation_dataset

# функция для создания пакетов данных


def create_data_loaders(train_dataset: Dataset,
                        validation_dataset: Dataset,
                        batch_size: int = BATCH_SIZE,
                        random_seed: int = RANDOM_SEED,
                        ) -> tuple[DataLoader, DataLoader]:
    if batch_size <= 0:
        raise ValueError("Размер пакета должен быть положительным")

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=batch_size, shuffle=True, generator=generator)

    validation_loader = DataLoader(
        dataset=validation_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, validation_loader
