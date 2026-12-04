"""Point d'entrée CLI du pipeline ML."""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from model_pipeline import (
    evaluate_model,
    load_model,
    predict_model,
    prepare_data,
    save_model,
    train_model,
)

STEPS = ["prepare", "train", "save", "load", "evaluate", "predict", "all"]


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - réadmission")
    parser.add_argument("--step", choices=STEPS, default="all", help="Étape")
    parser.add_argument(
        "--data", default="diabetic_data.csv", help="Fichier CSV d'entrée"
    )
    parser.add_argument("--model", default="model.joblib", help="Fichier modèle")
    parser.add_argument("--n", type=int, default=10, help="Nombre de lignes à prédire")
    return parser.parse_args()


def archive_model(model_path):
    """Copie le modèle dans models/ avec un horodatage (versioning)."""
    target_dir = Path("models")
    target_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = target_dir / f"model_{stamp}.joblib"
    shutil.copy(model_path, target)
    print(f"Version archivée : {target}")


def main():
    args = parse_args()

    if args.step == "load":
        model = load_model(args.model)
        print(f"Modèle : {type(model).__name__}, classes : {model.classes_}")
        return
    if args.step == "save":
        load_model(args.model)
        archive_model(args.model)
        return

    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.step == "prepare":
        print(f"X_train : {X_train.shape} | X_test : {X_test.shape}")
    elif args.step == "train":
        save_model(train_model(X_train, y_train, track=True), args.model)
    elif args.step == "evaluate":
        evaluate_model(load_model(args.model), X_test, y_test, track=True)
    elif args.step == "predict":
        model = load_model(args.model)
        print(predict_model(model, X_test, args.n))
    else:
        model = train_model(X_train, y_train, track=True)
        evaluate_model(model, X_test, y_test, track=True)
        save_model(model, args.model)


if __name__ == "__main__":
    main()
