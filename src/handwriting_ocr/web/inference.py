import base64
import binascii
import re

import pandas as pd
import torch

from ..config import MAPPING_FILE
from ..predict import preprocess_image_bytes
from ..utils import get_device, load_trained_model


DATA_URL_PATTERN = re.compile(
    r"^data:(image/(?:png|jpeg));base64,([A-Za-z0-9+/=\r\n]+)$"
)
MAX_IMAGE_BYTES = 1_500_000


def decode_image_data_url(image_data: str) -> tuple[bytes, str]:
    if not isinstance(image_data, str):
        raise ValueError("Поле image_data должно быть строкой")

    match = DATA_URL_PATTERN.fullmatch(image_data.strip())
    if match is None:
        raise ValueError("Ожидается PNG или JPEG в формате Data URL")

    mimetype, encoded = match.groups()
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Изображение содержит некорректный Base64") from error

    if not image_bytes:
        raise ValueError("Изображение пустое")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Изображение превышает лимит 1,5 МБ")

    return image_bytes, mimetype


def load_class_mapping() -> dict[int, str]:
    table = pd.read_csv(MAPPING_FILE, dtype={"char": str})
    return dict(zip(table["label"], table["char"]))


class CharacterRecognizer:
    def __init__(self) -> None:
        self.device = get_device()
        self.model, self.checkpoint = load_trained_model(self.device)
        self.class_mapping = load_class_mapping()

    @property
    def characters(self) -> list[str]:
        return list(self.class_mapping.values())

    def predict(self, image_bytes: bytes, top_k: int = 3) -> dict:
        image_tensor = preprocess_image_bytes(image_bytes).to(self.device)

        with torch.inference_mode():
            logits = self.model(image_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            count = min(top_k, probabilities.numel())
            top_probabilities, top_labels = torch.topk(probabilities, k=count)

        top_predictions = [
            {
                "label": int(label),
                "character": self.class_mapping[int(label)],
                "confidence": float(probability),
            }
            for label, probability in zip(
                top_labels.cpu().tolist(),
                top_probabilities.cpu().tolist(),
            )
        ]

        return {
            "character": top_predictions[0]["character"],
            "confidence": top_predictions[0]["confidence"],
            "top3": top_predictions,
        }
