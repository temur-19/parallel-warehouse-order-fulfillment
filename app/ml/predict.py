from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from collections.abc import Sequence
from decimal import Decimal
from typing import Any, Mapping, TypedDict

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path(__file__).resolve().with_name("model.pkl")
MODEL_META_PATH = Path(__file__).resolve().with_name("model_meta.json")
REVIEW_RISK_THRESHOLD = 0.50


def _load_threshold() -> float:
    if not MODEL_META_PATH.is_file():
        return 0.50

    with MODEL_META_PATH.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    threshold = metadata.get("fraud_threshold") if isinstance(metadata, dict) else None
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError(
            f"Invalid fraud_threshold in model metadata: {MODEL_META_PATH}"
        )
    return float(threshold)


FRAUD_THRESHOLD = _load_threshold()


class PredictionReason(TypedDict):
    feature: str | None
    value: float | str | None
    baseline: float | str | None
    impact_percentage_points: float
    description: str


class PredictionResult(TypedDict):
    risk_score: float
    model_risk_score: float
    contextual_risk_score: float
    fraud_threshold: float
    review_threshold: float
    is_fraud: bool
    reasons: list[PredictionReason]


FEATURE_LABELS = {
    "type": "Tranzaksiya turi",
    "step": "Tranzaksiya vaqti (step)",
    "amount": "Tranzaksiya summasi",
    "oldbalanceOrg": "Jo'natuvchining avvalgi balansi",
    "oldbalanceDest": "Qabul qiluvchining avvalgi balansi",
    "isFlaggedFraud": "Manbadagi firibgarlik belgisi",
}

CONTEXT_FEATURE_LABELS = {
    "is_new_device": "Yangi qurilma",
    "transactions_last_10_min": "Oxirgi 10 daqiqadagi urinishlar",
}


@lru_cache(maxsize=1)
def _load_model() -> tuple[list[Any], np.ndarray]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained CPU model not found at {MODEL_PATH}. "
            "Run `python -m app.ml.train --workers 16`."
        )

    try:
        artifact = joblib.load(MODEL_PATH)
    except AttributeError as error:
        raise ValueError(
            "The saved model uses a training-only class that is unavailable "
            "to the API. Retrain it with the current app.ml.train module."
        ) from error
    models = list(artifact) if isinstance(artifact, (list, tuple)) else [artifact]
    if not models:
        raise ValueError("CPU model artifact contains no estimators.")
    if any(not hasattr(model, "predict_proba") for model in models):
        raise ValueError("CPU model artifact contains an invalid estimator.")

    feature_names = getattr(models[0], "feature_names_in_", None)
    if feature_names is None:
        raise ValueError("CPU model does not expose feature_names_in_.")
    return models, np.asarray(feature_names, dtype=object)


def _model_probability(models: Sequence[Any], row: pd.DataFrame) -> float:
    if not models:
        raise ValueError("At least one trained estimator is required.")

    probabilities = []
    for model in models:
        classes = list(getattr(model, "classes_", (0, 1)))
        if 1 not in classes:
            raise ValueError("Loaded CPU model does not contain fraud class 1.")
        fraud_index = classes.index(1)
        probabilities.append(float(model.predict_proba(row)[0, fraud_index]))

    return float(np.clip(np.mean(probabilities), 0.0, 1.0))


async def predict_transaction(
    data: Mapping[str, Any], fraud_threshold: float | None = None
) -> PredictionResult:
    model, feature_names = _load_model()
    threshold = FRAUD_THRESHOLD if fraud_threshold is None else fraud_threshold
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("fraud_threshold must be between 0 and 1.")

    row_values: dict[str, Any] = {}
    for feature in feature_names:
        if feature in data:
            value = data[feature]
            row_values[str(feature)] = (
                float(value) if isinstance(value, Decimal) else value
            )
        elif feature in ("type", "nameDest", "nameOrig"):
            row_values[str(feature)] = data.get(feature, "TRANSFER")
        else:
            row_values[str(feature)] = 0

    row = pd.DataFrame([row_values], columns=[str(name) for name in feature_names])
    model_risk_score = _model_probability(model, row)

    recent_transaction_count = data.get("transactions_last_10_min", 0)
    is_new_device = data.get("is_new_device", False)
    if (
        isinstance(recent_transaction_count, bool)
        or not isinstance(recent_transaction_count, int)
        or recent_transaction_count < 0
    ):
        raise ValueError("transactions_last_10_min must be a non-negative integer.")
    if not isinstance(is_new_device, bool):
        raise ValueError("is_new_device must be a boolean.")

    impacts: list[tuple[str, Any, float | str | None, float]] = []
    for feature in feature_names:
        feature_name = str(feature)
        counterfactual = row.copy()
        if feature_name in ("type", "nameDest", "nameOrig"):
            counterfactual[feature_name] = ""
        else:
            counterfactual[feature_name] = 0
        counterfactual_score = _model_probability(model, counterfactual)
        impact = model_risk_score - counterfactual_score
        impacts.append(
            (
                FEATURE_LABELS.get(feature_name, feature_name),
                row_values[feature_name],
                None,
                impact,
            )
        )

    reasons: list[PredictionReason] = []
    for label, value, average, impact in sorted(
        impacts, key=lambda item: item[3], reverse=True
    ):
        if impact < 0.005 or len(reasons) == 3:
            continue
        reasons.append(
            {
                "feature": label,
                "value": value,
                "baseline": average,
                "impact_percentage_points": round(impact * 100, 1),
                "description": "Xususiyat modelning bahosiga bu tarzda ta'sir qildi.",
            }
        )
    if not reasons:
        reasons.append(
            {
                "feature": None,
                "value": None,
                "baseline": None,
                "impact_percentage_points": 0.0,
                "description": (
                    "Alohida bitta xususiyat risk bahosini sezilarli oshirmadi; "
                    "model barcha xususiyatlar uyg'unligiga qarab baho berdi."
                ),
            }
        )

    contextual_risk = min(
        0.70,
        (0.20 if is_new_device else 0.0)
        + min(recent_transaction_count, 5) * 0.10,
    )
    risk_score = max(model_risk_score, contextual_risk)
    contextual_impact_ratio = (
        max(0.0, contextual_risk - model_risk_score) / contextual_risk
        if contextual_risk
        else 0.0
    )
    if is_new_device:
        reasons.append(
            {
                "feature": CONTEXT_FEATURE_LABELS["is_new_device"],
                "value": "Ha",
                "baseline": None,
                "impact_percentage_points": round(
                    0.20 * contextual_impact_ratio * 100, 1
                ),
                "description": (
                    "Qurilma ushbu foydalanuvchi uchun bazada avval "
                    "ro‘yxatdan o‘tmagan."
                ),
            }
        )
    if recent_transaction_count:
        reasons.append(
            {
                "feature": CONTEXT_FEATURE_LABELS["transactions_last_10_min"],
                "value": recent_transaction_count,
                "baseline": 0,
                "impact_percentage_points": round(
                    min(recent_transaction_count, 5)
                    * 0.10
                    * contextual_impact_ratio
                    * 100,
                    1,
                ),
                "description": (
                    "Qiymat ushbu foydalanuvchining oxirgi 10 daqiqadagi "
                    "urinishlari sonidan olindi."
                ),
            }
        )

    return {
        "risk_score": risk_score,
        "model_risk_score": model_risk_score,
        "contextual_risk_score": contextual_risk,
        "fraud_threshold": threshold,
        "review_threshold": REVIEW_RISK_THRESHOLD,
        "is_fraud": model_risk_score >= threshold,
        "reasons": reasons,
    }
