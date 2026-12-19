import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import RANDOM_SEED, MODEL_FILE
from .model import CharacterCNN


def set_random_seed(
        seed: int = RANDOM_SEED
) -> None:
    random.seed(seed)
    np.random.seed(seed=seed)
    torch.manual_seed(seed=seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed=seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def validate_checkpoint(
    checkpoint: object,
) -> dict[str, Any]:
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint должен быть словарём")

    required_keys = {
        "model_state_dict",
        "num_classes",
    }
    missing_keys = required_keys - checkpoint.keys()

    if missing_keys:
        missing_text = ", ".join(sorted(missing_keys))
        raise ValueError(
            "В checkpoint отсутствуют обязательные поля: "
            f"{missing_text}"
        )

    num_classes = checkpoint["num_classes"]
    if (
        not isinstance(num_classes, int)
        or isinstance(num_classes, bool)
        or num_classes <= 0
    ):
        raise ValueError(
            "Поле num_classes должно быть положительным целым числом"
        )

    if not isinstance(checkpoint["model_state_dict"], dict):
        raise TypeError("model_state_dict должен быть словарём")

    return checkpoint


def load_trained_model(
    device: torch.device,
    model_file: Path = MODEL_FILE,
) -> tuple[CharacterCNN, dict[str, Any]]:
    if not model_file.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_file}"
        )

    loaded_object = torch.load(
        model_file,
        map_location=device,
        weights_only=True,
    )
    checkpoint = validate_checkpoint(loaded_object)

    model = CharacterCNN(
        num_classes=checkpoint["num_classes"],
    )

    try:
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    except RuntimeError as error:
        raise RuntimeError(
            "Не удалось загрузить параметры модели. "
            "Вероятно, архитектура CharacterCNN изменилась."
        ) from error

    model = model.to(device)
    model.eval()

    return model, checkpoint
