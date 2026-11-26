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


# ----------------------------- FLOWS ------------------------------------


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


@flow(name="all", log_prints=True)
def flow_all():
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
