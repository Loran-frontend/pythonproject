import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import nn

from handwriting_ocr.predict import predict_character, preprocess_image


class FixedLogitsModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.tensor([0.0, 1.0, 2.0], device=images.device)
        return logits.repeat(images.shape[0], 1)


class PreprocessImageTests(unittest.TestCase):
    def test_rgba_image_becomes_normalized_model_input(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_file = Path(temporary_directory) / "character.png"
            image = Image.new("RGBA", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.line((18, 12, 46, 12), fill="black", width=6)
            draw.line((46, 12, 24, 52), fill="black", width=6)
            image.save(image_file)

            tensor = preprocess_image(image_file)

        self.assertEqual(tensor.shape, (1, 1, 28, 28))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertGreater(tensor.max().item(), 0.0)
        self.assertGreaterEqual(tensor.min().item(), 0.0)
        self.assertLessEqual(tensor.max().item(), 1.0)
        self.assertEqual(tensor[0, 0, 0, 0].item(), 0.0)

    def test_blank_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_file = Path(temporary_directory) / "blank.png"
            Image.new("RGB", (32, 32), "white").save(image_file)

            with self.assertRaisesRegex(ValueError, "пустое"):
                preprocess_image(image_file)

    def test_missing_image_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            preprocess_image(Path("definitely_missing_image.png"))


class PredictCharacterTests(unittest.TestCase):
    def test_returns_results_in_probability_order(self):
        results = predict_character(
            model=FixedLogitsModel(),
            image_tensor=torch.zeros(1, 1, 28, 28),
            class_mapping={0: "A", 1: "B", 2: "C"},
            device=torch.device("cpu"),
            top_k=3,
        )

        self.assertEqual([result[0] for result in results], [2, 1, 0])
        self.assertEqual([result[1] for result in results], ["C", "B", "A"])
        self.assertAlmostEqual(sum(result[2] for result in results), 1.0)

    def test_rejects_non_positive_top_k(self):
        with self.assertRaises(ValueError):
            predict_character(
                model=FixedLogitsModel(),
                image_tensor=torch.zeros(1, 1, 28, 28),
                class_mapping={0: "A", 1: "B", 2: "C"},
                device=torch.device("cpu"),
                top_k=0,
            )


if __name__ == "__main__":
    unittest.main()
