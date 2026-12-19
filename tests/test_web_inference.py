import base64
import unittest
from io import BytesIO

from PIL import Image, ImageDraw

from handwriting_ocr.predict import preprocess_image_bytes
from handwriting_ocr.web.inference import decode_image_data_url


def make_png_bytes(blank: bool = False) -> bytes:
    image = Image.new("RGB", (64, 64), "white")
    if not blank:
        draw = ImageDraw.Draw(image)
        draw.line((16, 10, 48, 10), fill="black", width=7)
        draw.line((48, 10, 24, 54), fill="black", width=7)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class ImageDataTests(unittest.TestCase):
    def test_decodes_png_data_url(self):
        image_bytes = make_png_bytes()
        encoded = base64.b64encode(image_bytes).decode("ascii")

        decoded, mimetype = decode_image_data_url(
            f"data:image/png;base64,{encoded}"
        )

        self.assertEqual(decoded, image_bytes)
        self.assertEqual(mimetype, "image/png")

    def test_rejects_malformed_data_url(self):
        for value in (None, "", "not-a-data-url", "data:image/png;base64,***"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decode_image_data_url(value)

    def test_canvas_bytes_become_expected_tensor(self):
        tensor = preprocess_image_bytes(make_png_bytes())

        self.assertEqual(tuple(tensor.shape), (1, 1, 28, 28))
        self.assertGreater(tensor.max().item(), 0.0)
        self.assertLessEqual(tensor.max().item(), 1.0)

    def test_blank_canvas_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "пустое"):
            preprocess_image_bytes(make_png_bytes(blank=True))


if __name__ == "__main__":
    unittest.main()
