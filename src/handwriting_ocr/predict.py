import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps

from config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAPPING_FILE,
    MODEL_FILE,
)
from model import CharacterCNN

CONTENT_SIZE = 20


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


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


def load_model(
        device: torch.device
) -> CharacterCNN:
    checkpoint = torch.load(
        MODEL_FILE,
        map_location=device,
        weights_only=True
    )

    model = CharacterCNN(
        checkpoint['num_classes']
    )

    model.load_state_dict(
        checkpoint['model_state_dict']
    )

    model = model.to(device)
    model.eval()

    return model


def preprocess_image(
        image_path: Path
) -> torch.Tensor:
    if not image_path.exists():
        raise FileNotFoundError(f"Файл по пути {image_path}, не найден")

    image = Image.open(image_path)
    image = image.convert('L')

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

    model = load_model(device)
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
