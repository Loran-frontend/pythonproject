import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from handwriting_ocr.model import CharacterCNN
from handwriting_ocr.utils import (
    get_device,
    load_trained_model,
    set_random_seed,
    validate_checkpoint,
)


class UtilsTests(unittest.TestCase):
    def test_random_seed_repeats_numpy_and_torch_values(self):
        set_random_seed(123)
        first_numpy = np.random.random(3)
        first_torch = torch.rand(3)

        set_random_seed(123)
        second_numpy = np.random.random(3)
        second_torch = torch.rand(3)

        np.testing.assert_array_equal(first_numpy, second_numpy)
        self.assertTrue(torch.equal(first_torch, second_torch))

    def test_device_is_cpu_or_cuda(self):
        self.assertIn(get_device().type, {"cpu", "cuda"})

    def test_validate_checkpoint_rejects_missing_fields(self):
        with self.assertRaisesRegex(ValueError, "num_classes"):
            validate_checkpoint({"model_state_dict": {}})

    def test_validate_checkpoint_rejects_invalid_class_count(self):
        for value in (0, -1, True, "47"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_checkpoint({
                        "model_state_dict": {},
                        "num_classes": value,
                    })

    def test_load_trained_model_restores_weights_and_eval_mode(self):
        original_model = CharacterCNN(num_classes=3)
        checkpoint = {
            "model_state_dict": original_model.state_dict(),
            "num_classes": 3,
            "epoch": 2,
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_file = Path(temporary_directory) / "model.pt"
            torch.save(checkpoint, model_file)

            loaded_model, loaded_checkpoint = load_trained_model(
                device=torch.device("cpu"),
                model_file=model_file,
            )

        self.assertFalse(loaded_model.training)
        self.assertEqual(loaded_checkpoint["epoch"], 2)
        for name, parameter in original_model.state_dict().items():
            self.assertTrue(
                torch.equal(parameter, loaded_model.state_dict()[name])
            )

    def test_load_trained_model_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_trained_model(
                device=torch.device("cpu"),
                model_file=Path("definitely_missing_model.pt"),
            )


if __name__ == "__main__":
    unittest.main()
