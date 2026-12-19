from flask import Blueprint, Response, current_app, jsonify, render_template, request
from sqlalchemy import text

from .extensions import db
from .inference import decode_image_data_url
from .models import Prediction


bp = Blueprint("web", __name__)


def _recognizer():
    return current_app.extensions["character_recognizer"]


def _ocr_client():
    return current_app.extensions["ocr_space_client"]


@bp.get("/")
def index():
    return render_template("index.html", characters=_recognizer().characters)


@bp.get("/history")
def history():
    predictions = (
        Prediction.query
        .order_by(Prediction.created_at.desc())
        .limit(100)
        .all()
    )
    return render_template("history.html", predictions=predictions)


@bp.get("/health")
def health():
    db.session.execute(text("SELECT 1"))
    return jsonify({
        "status": "ready",
        "model_loaded": _recognizer() is not None,
        "ocr_space_configured": _ocr_client().configured,
    })


@bp.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}

    try:
        image_bytes, mimetype = decode_image_data_url(payload.get("image_data"))
        local_result = _recognizer().predict(image_bytes, top_k=3)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    external_result = _ocr_client().recognize(image_bytes)

    prediction = Prediction(
        image_data=image_bytes,
        image_mimetype=mimetype,
        local_character=local_result["character"],
        local_confidence=local_result["confidence"],
        top_predictions=local_result["top3"],
        external_character=external_result["character"],
        external_status=external_result["status"],
        external_error=external_result["error"],
    )
    db.session.add(prediction)
    db.session.commit()

    return jsonify({
        "prediction_id": prediction.id,
        "local": local_result,
        "external": external_result,
    })


@bp.post("/api/predictions/<int:prediction_id>/feedback")
def save_feedback(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    payload = request.get_json(silent=True) or {}
    is_correct = payload.get("is_correct")

    if not isinstance(is_correct, bool):
        return jsonify({"error": "is_correct должно быть true или false"}), 400

    corrected_character = payload.get("corrected_character")
    if is_correct:
        corrected_character = prediction.local_character
    elif corrected_character not in _recognizer().characters:
        return jsonify({"error": "Выберите корректный символ"}), 400

    prediction.is_correct = is_correct
    prediction.corrected_character = corrected_character
    db.session.commit()

    return jsonify({
        "prediction_id": prediction.id,
        "is_correct": prediction.is_correct,
        "corrected_character": prediction.corrected_character,
    })


@bp.get("/api/predictions/<int:prediction_id>/image")
def prediction_image(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    return Response(
        prediction.image_data,
        mimetype=prediction.image_mimetype,
        headers={"Cache-Control": "private, max-age=300"},
    )
