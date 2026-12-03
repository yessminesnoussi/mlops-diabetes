"""API REST FastAPI exposant la fonction de prédiction du modèle."""

import os
from typing import Dict

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict_model

MODEL_PATH = os.environ.get("MODEL_PATH", "model.joblib")

app = FastAPI(
    title="API de prédiction de réadmission",
    description="Prédit la réadmission d'un patient diabétique "
    "(0 = NO, 1 = >30 jours, 2 = <30 jours).",
    version="1.0.0",
)

_model = None


def get_model():
    """Charge le modèle depuis le disque (une seule fois)."""
    global _model
    if _model is None:
        try:
            _model = load_model(MODEL_PATH)
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail=f"Modèle introuvable : {MODEL_PATH}. "
                "Lancez d'abord : python main.py --step train",
            )
    return _model


class PredictionRequest(BaseModel):
    """Les 42 variables du modèle (déjà encodées, comme à l'entraînement)."""

    features: Dict[str, float]

    model_config = {
        "json_schema_extra": {
            "example": {
                "features": {
                    "race": 0.7477841322249081,
                    "gender": 1,
                    "age": 9,
                    "admission_type_id": 1,
                    "discharge_disposition_id": 4,
                    "admission_source_id": 3,
                    "time_in_hospital": 10,
                    "payer_code": 0.395574160328597,
                    "medical_specialty": 0.07310889688108012,
                    "num_lab_procedures": 55,
                    "num_procedures": 1,
                    "num_medications": 31,
                    "number_outpatient": 0,
                    "number_emergency": 0,
                    "number_inpatient": 0,
                    "diag_1": 7,
                    "diag_2": 7,
                    "diag_3": 7,
                    "number_diagnoses": 8,
                    "max_glu_serum": 0,
                    "A1Cresult": 0,
                    "metformin": 0,
                    "repaglinide": 0,
                    "nateglinide": 0,
                    "chlorpropamide": 0,
                    "glimepiride": 0,
                    "glipizide": 0,
                    "glyburide": 0,
                    "tolbutamide": 0,
                    "pioglitazone": 0,
                    "rosiglitazone": 0,
                    "acarbose": 0,
                    "miglitol": 0,
                    "troglitazone": 0,
                    "tolazamide": 0,
                    "insulin": 1,
                    "glyburide-metformin": 0,
                    "glipizide-metformin": 0,
                    "glimepiride-pioglitazone": 0,
                    "metformin-rosiglitazone": 0,
                    "change": 0,
                    "diabetesMed": 1,
                }
            }
        }
    }


@app.get("/")
def root():
    return {"message": "API de prédiction en ligne. Documentation : /docs"}


@app.get("/health")
def health():
    get_model()
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/predict")
def predict(request: PredictionRequest):
    model = get_model()
    expected = list(model.feature_names_in_)
    missing = [name for name in expected if name not in request.features]
    unknown = [name for name in request.features if name not in expected]
    if missing or unknown:
        raise HTTPException(
            status_code=422,
            detail={"variables_manquantes": missing, "variables_inconnues": unknown},
        )
    try:
        X = pd.DataFrame([request.features])[expected]
        result = predict_model(model, X, n_rows=1).iloc[0]
        probabilities = model.predict_proba(X)[0]
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {error}")
    return {
        "prediction": int(result["prediction"]),
        "libelle": result["libelle"],
        "probabilites": {
            str(label): round(float(p), 4)
            for label, p in zip(model.classes_, probabilities)
        },
    }
