from datetime import datetime, timezone

from .extensions import db


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    image_data = db.Column(db.LargeBinary, nullable=False)
    image_mimetype = db.Column(
        db.String(32),
        nullable=False,
        default="image/png",
    )
    local_character = db.Column(db.String(1), nullable=False)
    local_confidence = db.Column(db.Float, nullable=False)
    top_predictions = db.Column(db.JSON, nullable=False)
    external_character = db.Column(db.String(8), nullable=True)
    external_status = db.Column(db.String(32), nullable=False)
    external_error = db.Column(db.Text, nullable=True)
    is_correct = db.Column(db.Boolean, nullable=True)
    corrected_character = db.Column(db.String(1), nullable=True)

    def feedback_label(self) -> str:
        if self.is_correct is True:
            return "Верно"
        if self.is_correct is False:
            return f"Исправлено: {self.corrected_character}"
        return "Нет отзыва"
