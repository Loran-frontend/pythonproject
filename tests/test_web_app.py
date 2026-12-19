import base64
import unittest
from io import BytesIO

from PIL import Image, ImageDraw

from handwriting_ocr.web import create_app
from handwriting_ocr.web.extensions import db
from handwriting_ocr.web.models import Prediction


class FakeRecognizer:
    characters = ["0", "1", "A", "B"]

    def predict(self, image_bytes, top_k=3):
        return {
            "character": "A",
            "confidence": 0.91,
            "top3": [
                {"label": 2, "character": "A", "confidence": 0.91},
                {"label": 3, "character": "B", "confidence": 0.06},
                {"label": 1, "character": "1", "confidence": 0.03},
            ],
        }


class FakeOCRClient:
    configured = True

    def __init__(self, status="success"):
        self.status = status

    def recognize(self, image_bytes):
        if self.status == "success":
            return {"status": "success", "character": "A", "error": None}
        return {"status": "timeout", "character": None, "error": "timeout"}


def image_data_url() -> str:
    image = Image.new("RGB", (48, 48), "white")
    draw = ImageDraw.Draw(image)
    draw.line((12, 38, 24, 8), fill="black", width=5)
    draw.line((24, 8, 36, 38), fill="black", width=5)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(
            test_config={
                "TESTING": True,
                "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
            },
            recognizer=FakeRecognizer(),
            ocr_client=FakeOCRClient(),
        )
        self.client = self.app.test_client()

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.drop_all()
            db.engine.dispose()

    def test_pages_and_health_are_available(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertIn("drawingCanvas", self.client.get("/").text)
        self.assertEqual(self.client.get("/history").status_code, 200)

        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json["status"], "ready")
        self.assertTrue(health.json["ocr_space_configured"])

    def test_prediction_is_returned_and_stored(self):
        response = self.client.post(
            "/api/predict",
            json={"image_data": image_data_url()},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["local"]["character"], "A")
        self.assertEqual(response.json["external"]["character"], "A")

        with self.app.app_context():
            prediction = db.session.get(Prediction, response.json["prediction_id"])
            self.assertIsNotNone(prediction)
            self.assertEqual(prediction.local_character, "A")
            self.assertEqual(prediction.external_status, "success")

    def test_feedback_updates_database(self):
        prediction = self.client.post(
            "/api/predict",
            json={"image_data": image_data_url()},
        ).json

        response = self.client.post(
            f"/api/predictions/{prediction['prediction_id']}/feedback",
            json={"is_correct": False, "corrected_character": "B"},
        )

        self.assertEqual(response.status_code, 200)
        with self.app.app_context():
            saved = db.session.get(Prediction, prediction["prediction_id"])
            self.assertFalse(saved.is_correct)
            self.assertEqual(saved.corrected_character, "B")

    def test_saved_image_can_be_downloaded(self):
        prediction_id = self.client.post(
            "/api/predict",
            json={"image_data": image_data_url()},
        ).json["prediction_id"]

        response = self.client.get(f"/api/predictions/{prediction_id}/image")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "image/png")
        self.assertTrue(response.data.startswith(b"\x89PNG"))

    def test_invalid_input_returns_400(self):
        response = self.client.post(
            "/api/predict",
            json={"image_data": "broken"},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json)

    def test_external_failure_does_not_break_local_prediction(self):
        self.app.extensions["ocr_space_client"] = FakeOCRClient("timeout")

        response = self.client.post(
            "/api/predict",
            json={"image_data": image_data_url()},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["local"]["character"], "A")
        self.assertEqual(response.json["external"]["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
