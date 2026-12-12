"""Build the deployment artifact and supporting files for the Streamlit app.

Run from the repository root:

    .venv/Scripts/python.exe scripts/build_artifacts.py
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from diabetes_prediction.data import load_clean_data  # noqa: E402
from diabetes_prediction.pipeline import make_xgb_pipeline  # noqa: E402
from explain import save_explainers  # noqa: E402

SEED = 12
ARTIFACTS = ROOT / "app" / "artifacts"
DATA_PATH = ROOT / "data" / "diabetic_data.csv"


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    cleaned = load_clean_data(str(DATA_PATH))
    X = cleaned.drop(columns=["readmit_30"])
    y = cleaned["readmit_30"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42)
    # Same split as the analysis notebook (no stratify).

    n_pos = int(y_train.sum())
    n_neg = int((y_train == 0).sum())
    pipeline = make_xgb_pipeline(
        X_train, n_pos=n_pos, n_neg=n_neg, random_state=SEED)
    pipeline.fit(X_train, y_train)

    probs = pipeline.predict_proba(X_test)[:, 1]
    labels = (probs >= 0.5).astype(int)
    metrics = {
        "test_roc_auc": float(roc_auc_score(y_test, probs)),
        "test_pr_auc": float(average_precision_score(y_test, probs)),
        "test_accuracy": float(accuracy_score(y_test, labels)),
        "test_precision": float(precision_score(y_test, labels, zero_division=0)),
        "test_recall": float(recall_score(y_test, labels, zero_division=0)),
        "test_f1": float(f1_score(y_test, labels, zero_division=0)),
        "positive_rate": float(y.mean()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    feature_columns = list(X_train.columns)
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "str"]).columns.tolist()

    numeric_meta = {}
    for col in numeric_cols:
        series = X[col]
        is_integer = bool(np.all(np.mod(series.dropna().to_numpy(), 1) == 0))
        default = (
            float(round(series.median())) if is_integer
            else float(series.median())
        )
        numeric_meta[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "default": default,
            "integer": is_integer,
            "step": 1 if is_integer else 0.1,
        }

    categorical_meta = {}
    for col in categorical_cols:
        categories = sorted(X[col].dropna().unique().tolist())
        categorical_meta[col] = {
            "categories": categories,
            "default": str(X[col].value_counts().index[0]),
        }

    package_versions = {
        name: version(name)
        for name in [
            "scikit-learn", "xgboost", "pandas", "numpy", "shap", "lime",
            "matplotlib", "streamlit", "cloudpickle", "joblib",
        ]
    }

    metadata = {
        "model_name": "XGBoost",
        "target": "readmit_30",
        "positive_label": "readmitted within 30 days",
        "threshold": 0.5,
        "feature_columns": feature_columns,
        "numeric": numeric_meta,
        "categorical": categorical_meta,
        "metrics": metrics,
        "versions": package_versions,
        "trained_on": "X_train (70% of the deduplicated cleaned data)",
    }

    artifact = {
        "pipeline": pipeline,
        "threshold": 0.5,
        "model_name": "XGBoost",
        "feature_columns": feature_columns,
        "positive_label": "readmitted within 30 days",
        "versions": package_versions,
    }

    joblib.dump(artifact, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")

    background = X_train.sample(n=min(500, len(X_train)), random_state=SEED)
    background.to_csv(ARTIFACTS / "background.csv", index=False)

    examples = X_test.head(3).copy()
    examples.insert(0, "example_id", [1, 2, 3])
    examples["actual_readmit_30"] = y_test.head(3).to_numpy()
    examples.to_csv(ARTIFACTS / "examples.csv", index=False)

    save_explainers(
        pipeline, background, metadata, ARTIFACTS / "explainers.joblib")

    # Reload and confirm predictions are unchanged.
    loaded = joblib.load(ARTIFACTS / "model.joblib")
    reloaded_probs = loaded["pipeline"].predict_proba(
        examples[feature_columns])[:, 1]
    original_probs = pipeline.predict_proba(examples[feature_columns])[:, 1]
    assert np.allclose(reloaded_probs, original_probs), "artifact reload mismatch"

    print(f"cleaned rows: {len(cleaned):,} | features: {len(feature_columns)}")
    print(f"train/test: {metrics['train_rows']:,}/{metrics['test_rows']:,}")
    print(
        f"test ROC-AUC: {metrics['test_roc_auc']:.4f} | "
        f"PR-AUC: {metrics['test_pr_auc']:.4f} | "
        f"accuracy@0.5: {metrics['test_accuracy']:.4f}")
    print("artifacts written to:", ARTIFACTS)
    for path in sorted(ARTIFACTS.iterdir()):
        print(f"  {path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
