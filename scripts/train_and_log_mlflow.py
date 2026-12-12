"""Train comparison models, log them to local MLflow, and register XGBoost.

The deployment app does NOT use MLflow at inference: it continues to load the
committed artifacts in app/artifacts/. This script is the experiment/lineage
layer and is a development dependency only.

Run from the repository root:

    .venv/Scripts/python.exe scripts/train_and_log_mlflow.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from lightgbm import LGBMClassifier
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from diabetes_prediction.data import load_clean_data  # noqa: E402
from diabetes_prediction.pipeline import build_preprocessor  # noqa: E402

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "diabetes-readmission"
REGISTERED_MODEL = "diabetes-readmission-xgb"
ARTIFACTS = ROOT / "app" / "artifacts"
SEED = 12


def metrics_for(y_true, probs, threshold: float = 0.5) -> dict:
    labels = (probs >= threshold).astype(int)
    return {
        "test_roc_auc": float(roc_auc_score(y_true, probs)),
        "test_pr_auc": float(average_precision_score(y_true, probs)),
        "test_accuracy": float(accuracy_score(y_true, labels)),
        "test_precision": float(
            precision_score(y_true, labels, zero_division=0)),
        "test_recall": float(recall_score(y_true, labels, zero_division=0)),
        "test_f1": float(f1_score(y_true, labels, zero_division=0)),
    }


def common_tags(role: str) -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    return {
        "dataset": "UCI Diabetes 130-US hospitals (ID 296)",
        "split": "70/30 random_state=42",
        "cv": "StratifiedKFold(3, shuffle, random_state=12)",
        "seed": str(SEED),
        "role": role,
        "git_commit": commit,
        "source": "scripts/train_and_log_mlflow.py",
        "python": sys.version.split()[0],
        "scikit_learn": version("scikit-learn"),
        "xgboost": version("xgboost"),
        "lightgbm": version("lightgbm"),
        "pandas": version("pandas"),
        "numpy": version("numpy"),
    }


def log_model(pipeline, input_example, requirements: list[str]) -> None:
    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        input_example=input_example,
        pip_requirements=requirements,
        serialization_format="pickle",
    )


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()

    cleaned = load_clean_data(str(ROOT / "data" / "diabetic_data.csv"))
    X = cleaned.drop(columns=["readmit_30"])
    y = cleaned["readmit_30"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42)
    n_pos = int(y_train.sum())
    n_neg = int((y_train == 0).sum())

    runs = {}
    summaries = {}

    # 1) Logistic baseline.
    baseline = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("model", LogisticRegression(
            C=0.1, l1_ratio=1, solver="liblinear", class_weight="balanced",
            max_iter=3000, random_state=SEED)),
    ])
    baseline.fit(X_train, y_train)
    baseline_metrics = metrics_for(
        y_test, baseline.predict_proba(X_test)[:, 1])
    with mlflow.start_run(run_name="logistic-baseline") as run:
        mlflow.log_params({
            "model": "LogisticRegression",
            "C": 0.1,
            "l1_ratio": 1,
            "solver": "liblinear",
            "class_weight": "balanced",
            "max_iter": 3000,
        })
        mlflow.log_metrics(baseline_metrics)
        mlflow.set_tags(common_tags("interpretable-baseline"))
        log_model(
            baseline,
            X_train.head(3),
            ["scikit-learn==1.9.1", "pandas==3.1.2", "numpy==2.5.5"],
        )
        runs["logistic"] = run.info.run_id
        summaries["logistic-baseline"] = {
            "run_id": run.info.run_id,
            "params": {"C": 0.1, "l1_ratio": 1, "solver": "liblinear"},
            "metrics": baseline_metrics,
        }

    # 2) LightGBM comparison model.
    lgbm_params = {
        "n_estimators": 700,
        "num_leaves": 63,
        "max_depth": 5,
        "learning_rate": 0.01,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
        "reg_alpha": 1,
        "reg_lambda": 10,
        "scale_pos_weight": n_neg / n_pos,
        "objective": "binary",
        "n_jobs": -1,
        "random_state": SEED,
        "verbosity": -1,
    }
    lightgbm = Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("model", LGBMClassifier(**lgbm_params)),
    ])
    lightgbm.fit(X_train, y_train)
    lightgbm_metrics = metrics_for(
        y_test, lightgbm.predict_proba(X_test)[:, 1])
    with mlflow.start_run(run_name="lightgbm-comparison") as run:
        mlflow.log_params(lgbm_params)
        mlflow.log_metrics(lightgbm_metrics)
        mlflow.set_tags(common_tags("black-box-comparison"))
        log_model(
            lightgbm,
            X_train.head(3),
            [
                "scikit-learn==1.9.1", "lightgbm==4.7.0",
                "pandas==3.1.2", "numpy==2.5.5",
            ],
        )
        runs["lightgbm"] = run.info.run_id
        summaries["lightgbm-comparison"] = {
            "run_id": run.info.run_id,
            "params": {k: v for k, v in lgbm_params.items()
                       if isinstance(v, (int, float, str))},
            "metrics": lightgbm_metrics,
        }

    # 3) Final XGBoost model: log the exact committed serving artifact.
    artifact = joblib.load(ARTIFACTS / "model.joblib")
    pipeline = artifact["pipeline"]
    metadata = json.loads(
        (ARTIFACTS / "feature_metadata.json").read_text(encoding="utf-8"))
    xgb_params = {
        key: value
        for key, value in pipeline.named_steps["model"].get_params().items()
        if isinstance(value, (int, float, str, bool)) or value is None
    }
    xgb_probs = pipeline.predict_proba(X_test)[:, 1]
    xgb_metrics = metrics_for(y_test, xgb_probs)

    with mlflow.start_run(run_name="xgboost-final") as run:
        mlflow.log_params(xgb_params)
        mlflow.log_metrics(xgb_metrics)
        mlflow.set_tags(common_tags("final-deployed-model"))
        log_model(
            pipeline,
            X_train.head(3),
            [
                "scikit-learn==1.9.1", "xgboost==3.4.1",
                "pandas==3.1.2", "numpy==2.5.5",
            ],
        )
        model_version = mlflow.register_model(
            f"runs:/{run.info.run_id}/model", REGISTERED_MODEL)
        client.set_registered_model_alias(
            REGISTERED_MODEL, "champion", model_version.version)
        client.update_model_version(
            REGISTERED_MODEL,
            model_version.version,
            description=(
                "XGBoost pipeline selected by CV ROC-AUC; served by the "
                "Streamlit app via app/artifacts/model.joblib."),
        )

        runs["xgboost"] = run.info.run_id
        summaries["xgboost-final"] = {
            "run_id": run.info.run_id,
            "params": xgb_params,
            "metrics": xgb_metrics,
            "registered_model": REGISTERED_MODEL,
            "model_version": str(model_version.version),
            "alias": "champion",
        }

        mlflow_metadata = {
            "tracking_uri": TRACKING_URI,
            "experiment_name": EXPERIMENT,
            "runs": runs,
            "registered_model": REGISTERED_MODEL,
            "model_version": str(model_version.version),
            "alias": "champion",
            "xgboost_run_id": run.info.run_id,
            "git_commit": common_tags("final")["git_commit"],
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (ARTIFACTS / "mlflow_metadata.json").write_text(
            json.dumps(mlflow_metadata, indent=2), encoding="utf-8")
        (ROOT / "experiments" / "mlflow_runs.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8")

        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "write_manifest.py")],
            check=True,
        )

        for path in [
            ARTIFACTS / "MANIFEST.json",
            ARTIFACTS / "feature_metadata.json",
            ARTIFACTS / "mlflow_metadata.json",
            ROOT / "experiments" / "experiment_log.md",
            ROOT / "experiments" / "mlflow_runs.json",
            ROOT / "REPORT.md",
            ROOT / "requirements.txt",
        ]:
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="docs")

    print("MLflow experiment:", EXPERIMENT)
    for name, summary in summaries.items():
        print(
            f"  {name:24} run={summary['run_id']} "
            f"ROC-AUC={summary['metrics']['test_roc_auc']:.4f}")
    print(
        f"registered: {REGISTERED_MODEL} "
        f"version={model_version.version} alias=champion")
    print("metadata:", ARTIFACTS / "mlflow_metadata.json")
    print("run summary:", ROOT / "experiments" / "mlflow_runs.json")


if __name__ == "__main__":
    main()
