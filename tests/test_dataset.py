import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from handwriting_ocr.dataset import (
    EMNISTDataset,
    create_data_loaders,
    load_emnist_csv,
    split_train_and_validation,
)


class EMNISTDatasetTests(unittest.TestCase):
    def test_item_has_expected_shape_type_and_range(self):
        images = np.zeros((2, 28, 28), dtype=np.uint8)
        images[0, 0, 0] = 255
        labels = np.array([3, 7], dtype=np.int64)

        dataset = EMNISTDataset(images, labels)
        image, label = dataset[0]

        self.assertEqual(len(dataset), 2)
        self.assertEqual(image.shape, (1, 28, 28))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(label.dtype, torch.int64)
        self.assertEqual(label.item(), 3)
        self.assertEqual(image[0, 0, 0].item(), 1.0)
        self.assertGreaterEqual(image.min().item(), 0.0)
        self.assertLessEqual(image.max().item(), 1.0)

    def test_rejects_different_image_and_label_counts(self):
        images = np.zeros((2, 28, 28), dtype=np.uint8)
        labels = np.array([0], dtype=np.int64)

        with self.assertRaisesRegex(ValueError, "не совпадает"):
            EMNISTDataset(images, labels)

    def test_split_preserves_class_proportions(self):
        images = np.zeros((20, 28, 28), dtype=np.uint8)
        labels = np.array([0] * 10 + [1] * 10, dtype=np.int64)

        train, validation = split_train_and_validation(
            images,
            labels,
            validation_fraction=0.2,
            random_seed=42,
        )

        self.assertEqual(len(train), 16)
        self.assertEqual(len(validation), 4)
        validation_labels = labels[np.asarray(validation.indices)]
        np.testing.assert_array_equal(
            np.bincount(validation_labels, minlength=2),
            np.array([2, 2]),
        )

    def test_split_rejects_invalid_fraction(self):
        images = np.zeros((4, 28, 28), dtype=np.uint8)
        labels = np.array([0, 0, 1, 1], dtype=np.int64)

        for fraction in (0, 1, -0.1, 1.1):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    split_train_and_validation(
                        images,
                        labels,
                        validation_fraction=fraction,
                    )

    def test_data_loader_builds_batches(self):
        images = np.zeros((10, 28, 28), dtype=np.uint8)
        labels = np.arange(10, dtype=np.int64)
        dataset = EMNISTDataset(images, labels)

        train_loader, validation_loader = create_data_loaders(
            dataset,
            dataset,
            batch_size=4,
            random_seed=42,
        )
        train_images, train_labels = next(iter(train_loader))
        validation_images, validation_labels = next(iter(validation_loader))

        self.assertEqual(train_images.shape, (4, 1, 28, 28))
        self.assertEqual(train_labels.shape, (4,))
        self.assertEqual(validation_images.shape, (4, 1, 28, 28))
        self.assertEqual(validation_labels.tolist(), [0, 1, 2, 3])

    def test_load_emnist_csv_restores_image_shape(self):
        row = {"label": 5, "char": "5"}
        row.update({f"pixel_{index}": index % 256 for index in range(784)})

        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_file = Path(temporary_directory) / "sample.csv"
            pd.DataFrame([row]).to_csv(csv_file, index=False)

            images, labels = load_emnist_csv([csv_file])

        self.assertEqual(images.shape, (1, 28, 28))
        self.assertEqual(images.dtype, np.uint8)
        self.assertEqual(labels.tolist(), [5])


if __name__ == "__main__":
    unittest.main()
