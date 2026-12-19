import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask

from .extensions import db
from .inference import CharacterRecognizer
from .ocr_space import OCRSpaceClient
from .routes import bp


def create_app(
    test_config: dict | None = None,
    recognizer=None,
    ocr_client=None,
) -> Flask:
    load_dotenv()

    app = Flask(
        __name__,
        instance_relative_config=True,
        template_folder="templates",
        static_folder="static",
    )
    database_path = Path(app.instance_path) / "app.db"
    app.config.from_mapping(
        SECRET_KEY=os.getenv("SECRET_KEY", "development-only-key"),
        SQLALCHEMY_DATABASE_URI=f"sqlite:///{database_path}",
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
        OCR_SPACE_API_KEY=os.getenv("OCR_SPACE_API_KEY"),
        OCR_SPACE_TIMEOUT=10.0,
    )
    if test_config:
        app.config.update(test_config)

    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    db.init_app(app)

    app.extensions["character_recognizer"] = recognizer or CharacterRecognizer()
    app.extensions["ocr_space_client"] = ocr_client or OCRSpaceClient(
        api_key=app.config.get("OCR_SPACE_API_KEY"),
        timeout=float(app.config["OCR_SPACE_TIMEOUT"]),
    )
    app.register_blueprint(bp)

    with app.app_context():
        db.create_all()

    return app
