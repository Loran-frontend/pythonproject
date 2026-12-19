import unittest

import torch

from handwriting_ocr.model import CharacterCNN


class CharacterCNNTests(unittest.TestCase):
    def test_output_shape_matches_batch_and_class_count(self):
        model = CharacterCNN(num_classes=47)
        images = torch.randn(8, 1, 28, 28)

        logits = model(images)

        self.assertEqual(logits.shape, (8, 47))

    def test_custom_class_count_changes_output_shape(self):
        model = CharacterCNN(num_classes=10)
        images = torch.randn(3, 1, 28, 28)

        logits = model(images)

        self.assertEqual(logits.shape, (3, 10))

    def test_backward_computes_parameter_gradients(self):
        model = CharacterCNN(num_classes=4)
        images = torch.randn(2, 1, 28, 28)
        labels = torch.tensor([1, 3])

        loss = torch.nn.CrossEntropyLoss()(model(images), labels)
        loss.backward()

        self.assertIsNotNone(model.conv1.weight.grad)
        self.assertIsNotNone(model.fc2.weight.grad)
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
