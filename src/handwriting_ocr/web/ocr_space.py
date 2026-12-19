import re

import requests


OCR_SPACE_URL = "https://api.ocr.space/parse/image"
CHARACTER_PATTERN = re.compile(r"[0-9A-Za-z]")


class OCRSpaceClient:
    def __init__(
        self,
        api_key: str | None,
        timeout: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout = timeout
        self.session = session or requests.Session()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def recognize(self, image_bytes: bytes) -> dict[str, str | None]:
        if not self.api_key:
            return self._result(
                status="not_configured",
                error="OCR_SPACE_API_KEY не настроен",
            )

        try:
            response = self.session.post(
                OCR_SPACE_URL,
                headers={"apikey": self.api_key},
                files={"file": ("character.png", image_bytes, "image/png")},
                data={
                    # Engine 3 лучше подходит для рукописных и одиночных
                    # символов. Auto оставляет выбор латиницы самому OCR.
                    "language": "auto",
                    "isOverlayRequired": "false",
                    "scale": "true",
                    "OCREngine": "3",
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout:
            return self._result(
                status="timeout",
                error="OCR.Space не ответил за отведённое время",
            )
        except (requests.RequestException, ValueError) as error:
            return self._result(status="unavailable", error=str(error))

        if payload.get("IsErroredOnProcessing"):
            message = payload.get("ErrorMessage") or payload.get("ErrorDetails")
            if isinstance(message, list):
                message = "; ".join(str(item) for item in message)
            return self._result(status="error", error=str(message or "OCR error"))

        parsed_results = payload.get("ParsedResults") or []
        parsed_text = " ".join(
            str(item.get("ParsedText", ""))
            for item in parsed_results
            if isinstance(item, dict)
        )
        match = CHARACTER_PATTERN.search(parsed_text)
        if match is None:
            return self._result(
                status="no_text",
                error="OCR.Space не нашёл символ",
            )

        return self._result(status="success", character=match.group(0))

    @staticmethod
    def _result(
        status: str,
        character: str | None = None,
        error: str | None = None,
    ) -> dict[str, str | None]:
        return {
            "status": status,
            "character": character,
            "error": error,
        }
