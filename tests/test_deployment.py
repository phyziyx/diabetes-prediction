"""Local smoke tests for the deployment app and explanation utilities.

Run with:

    .venv/Scripts/python.exe tests/test_deployment.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from explain import (  # noqa: E402
    compare_methods,
    lime_local,
    load_explainers,
    shap_local,
)

ARTIFACTS = ROOT / "app" / "artifacts"


def load_assets():
    artifact = joblib.load(ARTIFACTS / "model.joblib")
    metadata = json.loads(
        (ARTIFACTS / "feature_metadata.json").read_text(encoding="utf-8"))
    examples = pd.read_csv(ARTIFACTS / "examples.csv")
    return artifact, metadata, examples


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_artifact_manifest() -> None:
    manifest = json.loads(
        (ARTIFACTS / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, info in manifest["artifacts"].items():
        path = ARTIFACTS / name
        assert path.exists(), name
        assert sha256(path) == info["sha256"], f"checksum mismatch: {name}"
    assert "never" in manifest["inference_policy"].lower()
    mlflow_path = ARTIFACTS / "mlflow_metadata.json"
    if mlflow_path.exists():
        mlflow = json.loads(mlflow_path.read_text(encoding="utf-8"))
        assert mlflow["registered_model"]
        assert mlflow["model_version"]
        assert mlflow["alias"] == "champion"
    print("artifact manifest: OK")


def test_explanations() -> None:
    artifact, metadata, examples = load_assets()
    pipeline = artifact["pipeline"]
    features = metadata["feature_columns"]
    row = examples.iloc[[0]][features]

    assert len(features) == 37
    assert set(metadata["numeric"]) | set(metadata["categorical"]) == set(features)
    assert len(examples) == 3

    explainer_path = ARTIFACTS / "explainers.joblib"
    assert explainer_path.exists(), explainer_path
    shap_explainer, bundle = load_explainers(
        explainer_path, pipeline, metadata)

    shap_result = shap_local(pipeline, row, shap_explainer, metadata)
    assert shap_result["abs_error"] < 1e-4
    assert shap_result["scale"].startswith("log-odds")
    assert len(shap_result["top3"]) == 3
    assert set(shap_result["top3"]) <= set(features)
    assert shap_result["prob_abs_error"] < 1e-6

    lime_result = lime_local(pipeline, row, bundle)
    assert np.isfinite(lime_result["weighted_r2"])
    assert 0.0 <= lime_result["local_surrogate_prob"] <= 1.0
    assert 0.0 <= lime_result["blackbox_prob"] <= 1.0
    assert len(lime_result["top3"]) == 3
    assert set(lime_result["top3"]) <= set(features)

    agreement = compare_methods(shap_result["values"], lime_result["values"])
    assert 0.0 <= agreement["top3_agreement"] <= 1.0
    assert set(agreement["shared"]) <= set(features)
    if agreement["directional_agreement"] is not None:
        assert 0.0 <= agreement["directional_agreement"] <= 1.0
    print("explanation utilities: OK")


def test_streamlit_app() -> None:
    from streamlit.testing.v1 import AppTest

    model_hash_before = sha256(ARTIFACTS / "model.joblib")

    app = AppTest.from_file(
        str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    app.run()
    assert not app.exception, app.exception

    app.selectbox(key="example_choice").set_value("Example 1").run()
    assert not app.exception, app.exception

    app.button[-1].click().run()
    assert not app.exception, app.exception

    assert sha256(ARTIFACTS / "model.joblib") == model_hash_before, (
        "the app modified the model artifact")

    metric_labels = [metric.label for metric in app.metric]
    for label in [
        "P(readmission within 30 days)",
        "P(no readmission)",
        "Predicted class",
        "Top-3 agreement",
        "Directional agreement",
    ]:
        assert label in metric_labels, (label, metric_labels)

    expander_labels = [expander.label for expander in app.expander]
    assert any("In plain language" in label for label in expander_labels), (
        expander_labels)
    assert any("MLflow lineage" in label for label in expander_labels), (
        expander_labels)

    markdown_text = " ".join(item.value for item in app.markdown)
    assert "not a diagnosis or medical advice" in markdown_text

    info_text = " ".join(item.value for item in app.info)
    assert "These are model-based clues" in info_text

    assert len(app.dataframe) >= 5
    print("streamlit app: OK")


if __name__ == "__main__":
    test_artifact_manifest()
    test_explanations()
    test_streamlit_app()
    print("all deployment checks passed")
