"""Pipeline Prefect : automatisation des étapes du projet MLOps."""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

PROJECT_DIR = Path(__file__).resolve().parent
PYTHON_BIN = sys.executable
MAIN_PY = "main.py"
REQUIREMENTS = "requirements.txt"
REPO_URL = "https://github.com/yessminesnoussi/mlops-diabetes.git"
CLONE_DIR = "mlops-diabetes"
API_HOST = "0.0.0.0"  # nosec B104
MLFLOW_DB = "sqlite:///mlflow.db"
MLFLOW_PORT = "5000"
# Fichiers scannés par les étapes de qualité et de sécurité (rien d'autre)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
TEST_FILES = ["test_model_pipeline.py"]


def _run(command):
    """Exécute une commande dans le dossier du projet.

    Lève une erreur si la commande échoue, ce qui fait échouer la task.
    """
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    result = subprocess.run(  # nosec B603
        command,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout:
        logger.info("\n%s", result.stdout)
    if result.stderr:
        logger.info("\n%s", result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(command)}")


def _main(*args):
    """Appelle main.py avec les arguments donnés."""
    _run([PYTHON_BIN, MAIN_PY, *args])


# ----------------------------- TASKS ------------------------------------
@task(name="fetch-project")
def fetch_project():
    """Récupère le projet depuis GitHub : pull s'il est déjà là, sinon clone."""
    if (PROJECT_DIR / ".git").exists():
        _run(["git", "pull", "--ff-only", "origin", "main"])
    else:
        _run(["git", "clone", REPO_URL, CLONE_DIR])


@task(name="install-dependencies")
def install_dependencies():
    _run(
        [
            PYTHON_BIN,
            "-m",
            "pip",
            "install",
            "--default-timeout=1000",
            "--retries",
            "10",
            "-r",
            REQUIREMENTS,
        ]
    )


@task(name="format-code")
def format_code():
    _run([PYTHON_BIN, "-m", "black", *CODE_FILES])


@task(name="code-quality")
def code_quality():
    _run([PYTHON_BIN, "-m", "flake8", "--max-line-length=88", *CODE_FILES])


@task(name="code-security")
def code_security():
    # -ll : ne signale que les problèmes de sévérité moyenne ou haute
    _run([PYTHON_BIN, "-m", "bandit", "-ll", "-q", *CODE_FILES])


@task(name="unit-tests")
def unit_tests():
    _run([PYTHON_BIN, "-m", "pytest", "-q", *TEST_FILES])


@task(name="prepare-data")
def prepare_data():
    _main("--step", "prepare")


@task(name="train-model")
def train_model():
    _main("--step", "train")


@task(name="save-model")
def save_model():
    _main("--step", "save")


@task(name="load-model")
def load_model():
    _main("--step", "load")


@task(name="evaluate-model")
def evaluate_model():
    _main("--step", "evaluate")


@task(name="start-api")
def start_api():
    """Lance l'API FastAPI (reste actif jusqu'à Ctrl+C)."""
    logger = get_run_logger()
    logger.info("API sur http://127.0.0.1:8000/docs (Ctrl+C pour arrêter)")
    subprocess.run(  # nosec B603
        [
            PYTHON_BIN,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            API_HOST,
            "--port",
            "8000",
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


@task(name="start-mlflow-ui")
def start_mlflow_ui():
    """Lance l'interface MLflow (reste actif jusqu'à Ctrl+C)."""
    logger = get_run_logger()
    logger.info("MLflow sur http://127.0.0.1:5000 (Ctrl+C pour arrêter)")
    subprocess.run(  # nosec B603
        [
            PYTHON_BIN,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            MLFLOW_DB,
            "--host",
            API_HOST,
            "--port",
            MLFLOW_PORT,
        ],
        cwd=PROJECT_DIR,
        check=True,
    )


# ----------------------------- FLOWS ------------------------------------
@flow(name="fetch", log_prints=True)
def flow_fetch():
    fetch_project()


@flow(name="install", log_prints=True)
def flow_install():
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train", log_prints=True)
def flow_train():
    prepare_data()
    train_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    load_model()
    evaluate_model()


@flow(name="api", log_prints=True)
def flow_api():
    load_model()
    start_api()


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    start_mlflow_ui()


@flow(name="all", log_prints=True)
def flow_all():
    fetch_project()
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    unit_tests()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()


FLOWS = {
    "mlflow": flow_mlflow,
    "api": flow_api,
    "fetch": flow_fetch,
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=sorted(FLOWS), default="all")
    return parser.parse_args()


if __name__ == "__main__":
    FLOWS[parse_args().flow]()
