import unittest

import requests

from handwriting_ocr.web.ocr_space import OCR_SPACE_URL, OCRSpaceClient


class FakeResponse:
    def __init__(self, payload, status_error=None):
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.last_call = None

    def post(self, url, **kwargs):
        self.last_call = (url, kwargs)
        if self.error:
            raise self.error
        return self.response


class OCRSpaceClientTests(unittest.TestCase):
    def test_parses_first_alphanumeric_character(self):
        session = FakeSession(FakeResponse({
            "IsErroredOnProcessing": False,
            "ParsedResults": [{"ParsedText": "  A\r\n"}],
        }))
        client = OCRSpaceClient("secret", session=session)

        result = client.recognize(b"png")

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["character"], "A")
        url, arguments = session.last_call
        self.assertEqual(url, OCR_SPACE_URL)
        self.assertEqual(arguments["headers"]["apikey"], "secret")
        self.assertEqual(arguments["data"]["OCREngine"], "3")
        self.assertEqual(arguments["data"]["language"], "auto")
        self.assertEqual(arguments["data"]["scale"], "true")

    def test_reports_api_processing_error(self):
        client = OCRSpaceClient(
            "secret",
            session=FakeSession(FakeResponse({
                "IsErroredOnProcessing": True,
                "ErrorMessage": ["Invalid image"],
            })),
        )

        result = client.recognize(b"bad")

        self.assertEqual(result["status"], "error")
        self.assertIn("Invalid image", result["error"])

    def test_timeout_does_not_raise(self):
        client = OCRSpaceClient(
            "secret",
            session=FakeSession(error=requests.Timeout()),
        )

        result = client.recognize(b"png")

        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["character"])

    def test_missing_key_is_reported_without_request(self):
        session = FakeSession()
        result = OCRSpaceClient(None, session=session).recognize(b"png")

        self.assertEqual(result["status"], "not_configured")
        self.assertIsNone(session.last_call)


if __name__ == "__main__":
    unittest.main()
