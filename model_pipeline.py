"""Fonctions modulaires du pipeline ML (réadmission de patients diabétiques)."""

import os
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

AGE_MAPPING = {
    "[0-10)": 1,
    "[10-20)": 2,
    "[20-30)": 3,
    "[30-40)": 4,
    "[40-50)": 5,
    "[50-60)": 6,
    "[60-70)": 7,
    "[70-80)": 8,
    "[80-90)": 9,
    "[90-100)": 10,
}
GENDER_MAPPING = {"Female": 0, "Male": 1, "Unknown/Invalid": 2}
CHANGE_MAPPING = {"No": 0, "Ch": 1}
DIABETES_MED_MAPPING = {"No": 0, "Yes": 1}
A1C_MAPPING = {"Not measured": 0, "Norm": 1, ">7": 2, ">8": 3}
GLUCOSE_MAPPING = {"Not measured": 0, "Norm": 1, ">200": 2, ">300": 3}
MEDICATION_MAPPING = {"No": 0, "Steady": 1, "Up": 2, "Down": 3}
READMITTED_MAPPING = {"NO": 0, ">30": 1, "<30": 2}

MEDICATION_COLUMNS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

ADMISSION_TYPE_MAPPING = {1: 1, 2: 2, 3: 3, 4: 4, 5: 0, 6: 0, 7: 5, 8: 0}
DISCHARGE_MAPPING = {
    18: 0,
    25: 0,
    26: 0,
    1: 1,
    2: 2,
    5: 2,
    9: 2,
    27: 2,
    30: 2,
    3: 3,
    4: 3,
    15: 3,
    22: 3,
    23: 3,
    24: 3,
    28: 3,
    29: 3,
    6: 4,
    8: 4,
    13: 5,
    14: 5,
    11: 6,
    19: 6,
    20: 6,
    21: 6,
    12: 7,
    16: 7,
    17: 7,
    7: 8,
    10: 9,
}
ADMISSION_SOURCE_MAPPING = {
    9: 0,
    15: 0,
    17: 0,
    20: 0,
    21: 0,
    1: 1,
    2: 1,
    3: 1,
    4: 2,
    5: 2,
    6: 2,
    10: 2,
    22: 2,
    25: 2,
    26: 2,
    7: 3,
    8: 4,
    18: 5,
    19: 5,
    11: 6,
    12: 6,
    13: 6,
    14: 6,
    23: 6,
    24: 6,
}

# Plages ICD-9 -> catégorie simplifiée
ICD9_RANGES = [
    (1, 139, 1),
    (140, 239, 2),
    (240, 279, 3),
    (280, 289, 4),
    (290, 319, 5),
    (320, 389, 6),
    (390, 459, 7),
    (460, 519, 8),
    (520, 579, 9),
    (580, 629, 10),
    (630, 679, 11),
    (680, 709, 12),
    (710, 739, 13),
    (740, 759, 14),
    (760, 779, 15),
    (780, 799, 16),
    (800, 999, 17),
]

TARGET = "readmitted"
GROUP_COLUMN = "patient_nbr"
EXCLUDED_COLUMNS = [GROUP_COLUMN, TARGET, "examide", "citoglipton"]

# Configuration MLflow
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT = "readmission-diabetes"
MLFLOW_MODEL_NAME = "readmission-rf"
RUN_ID_FILE = Path("mlflow_run_id.txt")


def classify_icd9(code):
    """Retourne la catégorie simplifiée (0 à 19) d'un code diagnostic ICD-9."""
    if pd.isna(code):
        return 0
    code = str(code).strip()
    if code.startswith("V"):
        return 18
    if code.startswith("E"):
        return 19
    try:
        value = float(code)
    except ValueError:
        return 0
    for low, high, category in ICD9_RANGES:
        if low <= value <= high + 0.999:
            return category
    return 0


def prepare_data(csv_path, test_size=0.20, random_state=42):
    """Charge le CSV, nettoie, encode et sépare train/test par patient.

    Args:
        csv_path (str): chemin du fichier diabetic_data.csv.
        test_size (float): proportion de patients dans le jeu de test.
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: X_train, X_test, y_train, y_test.
    """
    df = pd.read_csv(csv_path)
    required = [TARGET, GROUP_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans {csv_path} : {missing}")

    # Valeurs manquantes et colonnes inutiles
    df = df.replace("?", np.nan)
    df = df.drop(columns=["weight", "encounter_id"], errors="ignore")

    for col in ["A1Cresult", "max_glu_serum"]:
        df[col] = df[col].fillna("Not measured")
    for col in [
        "medical_specialty",
        "payer_code",
        "race",
        "diag_1",
        "diag_2",
        "diag_3",
    ]:
        df[col] = df[col].fillna("Unknown")

    # Encodages ordinaux / binaires
    df["age"] = df["age"].map(AGE_MAPPING)
    df["gender"] = df["gender"].map(GENDER_MAPPING)
    df["change"] = df["change"].map(CHANGE_MAPPING)
    df["diabetesMed"] = df["diabetesMed"].map(DIABETES_MED_MAPPING)
    df["A1Cresult"] = df["A1Cresult"].map(A1C_MAPPING)
    df["max_glu_serum"] = df["max_glu_serum"].map(GLUCOSE_MAPPING)
    for col in MEDICATION_COLUMNS:
        df[col] = df[col].map(MEDICATION_MAPPING)

    # Encodage par fréquence
    for col in ["race", "payer_code", "medical_specialty"]:
        df[col] = df[col].map(df[col].value_counts(normalize=True))

    # Diagnostics et identifiants administratifs
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(classify_icd9)
    df["admission_type_id"] = df["admission_type_id"].map(ADMISSION_TYPE_MAPPING)
    df["discharge_disposition_id"] = df["discharge_disposition_id"].map(
        DISCHARGE_MAPPING
    )
    df["admission_source_id"] = df["admission_source_id"].map(ADMISSION_SOURCE_MAPPING)
    df[TARGET] = df[TARGET].map(READMITTED_MAPPING)

    # X, y et groupes
    groups = df[GROUP_COLUMN]
    y = df[TARGET]
    X = df.drop(columns=[c for c in EXCLUDED_COLUMNS if c in df.columns])

    # Séparation sans patient commun entre train et test
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

    # Retrait des colonnes constantes (définies sur train)
    constant_cols = [
        c for c in X_train.columns if X_train[c].nunique(dropna=False) <= 1
    ]
    X_train = X_train.drop(columns=constant_cols)
    X_test = X_test.drop(columns=constant_cols)

    return X_train, X_test, y_train, y_test


def setup_mlflow():
    """Configure MLflow : base de suivi et expérience du projet."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def train_model(
    X_train,
    y_train,
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=20,
    random_state=42,
    track=False,
):
    """Entraîne un RandomForest (classes équilibrées) et retourne le modèle.

    Si track=True, l'entraînement est suivi avec MLflow : hyperparamètres
    (log_param) et modèle (log_model, enregistré dans le Model Registry).
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    if not track:
        model.fit(X_train, y_train)
        return model

    setup_mlflow()
    with mlflow.start_run(run_name="random-forest") as run:
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("min_samples_leaf", min_samples_leaf)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("n_train_rows", len(X_train))
        model.fit(X_train, y_train)
        sample = X_train.head(5)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=mlflow.models.infer_signature(sample, model.predict(sample)),
            registered_model_name=MLFLOW_MODEL_NAME,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        # Mémorise le run pour y ajouter les métriques à l'évaluation
        RUN_ID_FILE.write_text(run.info.run_id)
    return model


def evaluate_model(model, X_test, y_test, track=False):
    """Affiche accuracy et rapport de classification, retourne l'accuracy.

    Si track=True, les métriques sont enregistrées dans MLflow (log_metric)
    dans le run créé à l'entraînement.
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report_args = {
        "labels": [0, 1, 2],
        "target_names": ["NO", ">30 jours", "<30 jours"],
        "zero_division": 0,
    }
    report_text = classification_report(y_test, y_pred, **report_args)
    print("Accuracy :", round(acc, 4))
    print("\nRapport de classification :")
    print(report_text)

    if track:
        report = classification_report(y_test, y_pred, output_dict=True, **report_args)
        setup_mlflow()
        run_id = RUN_ID_FILE.read_text().strip() if RUN_ID_FILE.exists() else None
        with mlflow.start_run(run_id=run_id, run_name=None if run_id else "evaluation"):
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_macro", report["macro avg"]["f1-score"])
            for index, name in enumerate(["NO", ">30 jours", "<30 jours"]):
                mlflow.log_metric(f"recall_class_{index}", report[name]["recall"])
                mlflow.log_metric(f"precision_class_{index}", report[name]["precision"])
            # Artefact : le rapport de classification complet
            with tempfile.TemporaryDirectory() as tmp:
                report_file = Path(tmp) / "classification_report.txt"
                report_file.write_text(report_text)
                mlflow.log_artifact(str(report_file))
    return acc


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(path)
    print(f"Modèle chargé depuis {path}")
    return model


def predict_model(model, X, n_rows=10):
    """Prédit la classe de réadmission des n premières lignes de X.

    Returns:
        pandas.DataFrame: colonnes 'prediction' (0/1/2) et 'libelle'.
    """
    labels = {0: "NO", 1: ">30 jours", 2: "<30 jours"}
    predictions = model.predict(X.head(n_rows))
    return pd.DataFrame(
        {
            "prediction": predictions,
            "libelle": [labels[int(p)] for p in predictions],
        },
        index=X.head(n_rows).index,
    )
