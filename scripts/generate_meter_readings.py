# Создано с использованием нейронной сети

import argparse
import csv
from pathlib import Path

import easyocr
import numpy as np
import pytesseract
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "csv" / "emnist_balanced_test.csv"
OUT_CSV = ROOT / "data" / "csv" / "meter_readings_ocr.csv"

SEED = 42
READING_DIGITS = 5
MAX_READING = 10 ** READING_DIGITS
TARIFF_RUB_PER_M3 = 50
SCALE = 3
PADDING = 20
TESSERACT_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789"

FIELDS = [
    "form_id", "engine", "previous_reading", "true_reading", "recognized_reading",
    "is_correct", "wrong_digits", "true_consumption_m3", "billed_consumption_m3",
    "true_amount_rub", "billed_amount_rub", "amount_error_rub",
]


def load_digits() -> dict[int, np.ndarray]:
    images = {digit: [] for digit in range(10)}
    with TEST_CSV.open() as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[1].isdigit():
                images[int(row[1])].append(
                    np.array(row[2:], dtype=np.uint8).reshape(28, 28))
    return {digit: np.stack(items) for digit, items in images.items()}


def render_number(number: str, digits: dict[int, np.ndarray], rng: np.random.Generator) -> Image.Image:
    parts = [digits[int(ch)][rng.integers(len(digits[int(ch)]))]
             for ch in number]

    line = 255 - np.hstack(parts)
    line = np.pad(line, PADDING // SCALE, constant_values=255)
    image = Image.fromarray(line)
    return image.resize((image.width * SCALE, image.height * SCALE), Image.Resampling.BICUBIC)


def read_tesseract(image: Image.Image) -> str:
    return "".join(pytesseract.image_to_string(image, config=TESSERACT_CONFIG).split())


def make_easyocr_reader(reader: easyocr.Reader):
    def read(image: Image.Image) -> str:
        results = reader.readtext(
            np.array(image), allowlist="0123456789", detail=0)
        return "".join(results)
    return read


def wrong_digit_count(true: str, recognized: str) -> int:
    longest = max(len(true), len(recognized))
    return sum(a != b for a, b in zip(true.ljust(longest), recognized.ljust(longest)))


def make_row(form_id: int, engine: str, previous: int, true: int, recognized: str) -> dict:
    true_text = f"{true:0{READING_DIGITS}d}"
    consumption = true - previous
    true_amount = consumption * TARIFF_RUB_PER_M3
    valid = len(recognized) == READING_DIGITS
    billed = int(recognized) - previous if valid else ""
    billed_amount = billed * TARIFF_RUB_PER_M3 if valid else ""
    return {
        "form_id": form_id,
        "engine": engine,
        "previous_reading": f"{previous:0{READING_DIGITS}d}",
        "true_reading": true_text,
        "recognized_reading": recognized,
        "is_correct": int(recognized == true_text),
        "wrong_digits": wrong_digit_count(true_text, recognized),
        "true_consumption_m3": consumption,
        "billed_consumption_m3": billed,
        "true_amount_rub": true_amount,
        "billed_amount_rub": billed_amount,
        "amount_error_rub": billed_amount - true_amount if valid else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forms", type=int, default=2000)
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    digits = load_digits()
    engines = {
        "tesseract": read_tesseract,
        "easyocr": make_easyocr_reader(easyocr.Reader(["en"], verbose=False)),
    }

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        for form_id in range(1, args.forms + 1):
            previous = int(rng.integers(0, MAX_READING - 100))
            consumption = int(rng.integers(1, 16))
            true = previous + consumption
            image = render_number(f"{true:0{READING_DIGITS}d}", digits, rng)
            for engine, read in engines.items():
                writer.writerow(
                    make_row(form_id, engine, previous, true, read(image)))
            if form_id % 200 == 0:
                print(f"{form_id}/{args.forms}", flush=True)


if __name__ == "__main__":
    main()
