import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps

from .config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAPPING_FILE,
    MODEL_FILE,
)
from .model import CharacterCNN
from .utils import get_device, load_trained_model

CONTENT_SIZE = 20


def load_class_mapping() -> dict[int, str]:
    mapping_table = pd.read_csv(
        MAPPING_FILE,
        dtype={"char": str}
    )

    return dict(
        zip(
            mapping_table["label"],
            mapping_table["char"]
        )
    )


def preprocess_image(
        image_path: Path
) -> torch.Tensor:
    if not image_path.exists():
        raise FileNotFoundError(f"Файл по пути {image_path}, не найден")

    with Image.open(image_path) as image:
        return preprocess_pil_image(image)


def preprocess_image_bytes(image_bytes: bytes) -> torch.Tensor:
    if not image_bytes:
        raise ValueError("Изображение пустое")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            return preprocess_pil_image(image)
    except OSError as error:
        raise ValueError("Не удалось прочитать изображение") from error


def preprocess_pil_image(image: Image.Image) -> torch.Tensor:
    image = image.convert("L")

    image_array = np.array(image)

    if image_array.mean() > 127:
        image = ImageOps.invert(image)

    bounding_box = image.getbbox()

    if bounding_box is None:
        raise ValueError("Изображение пустое, символов не найдено")

    image = image.crop(bounding_box)

    image.thumbnail(
        (CONTENT_SIZE, CONTENT_SIZE),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        mode="L",
        color=0,
        size=(IMAGE_WIDTH, IMAGE_HEIGHT)
    )

    left = (IMAGE_WIDTH - image.width) // 2
    top = (IMAGE_HEIGHT - image.height) // 2

    canvas.paste(
        image,
        (left, top)
    )

    image_array = np.array(
        canvas,
        dtype=np.float32
    )

    image_tensor = torch.from_numpy(image_array)
    image_tensor = image_tensor / 255.0

    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


def predict_character(
    model: CharacterCNN,
    image_tensor: torch.Tensor,
    class_mapping: dict[int, str],
    device: torch.device,
    top_k: int = 3
) -> list[tuple[int, str, float]]:
    if top_k <= 0:
        raise ValueError(
            "Количество результатов top_k должно быть положительным"
        )

    image_tensor = image_tensor.to(device)

    with torch.inference_mode():
        logits = model(image_tensor)

        probabilities = torch.softmax(

            logits,
            dim=1
        )[0]

        top_k = min(
            top_k,
            probabilities.numel()
        )

        top_probabilities, top_labels = torch.topk(
            probabilities,
            k=top_k
        )

    results = []

    for label, probability in zip(
        top_labels.cpu().tolist(),
        top_probabilities.cpu().tolist()
    ):
        character = class_mapping[label]

        results.append(
            (label, character, probability)
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Распознавание одного рукописного символа"
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Путь к изображению символа"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Количество наиболее вероятных ответов"
    )

    arguments = parser.parse_args()

    device = get_device()

    model, _ = load_trained_model(
        device=device,
    )
    class_mapping = load_class_mapping()

    image_tensor = preprocess_image(arguments.image)

    results = predict_character(
        model=model,
        image_tensor=image_tensor,
        class_mapping=class_mapping,
        device=device,
        top_k=arguments.top_k,
    )

    print("\nРезультаты:")

    for label, character, probability in results:
        print(
            f"Класс {label:2d} "
            f"({character}): "
            f"{probability * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
