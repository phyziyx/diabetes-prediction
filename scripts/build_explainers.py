"""Build the serialized SHAP and LIME explainer artifact.

This script does not refit the model. It loads the saved deployment pipeline and
the saved LIME background, builds the explainers once, and writes
``app/artifacts/explainers.joblib``. The Streamlit app loads that file at
startup and never constructs or fits explainers during a prediction.

Run from the repository root:

    .venv/Scripts/python.exe scripts/build_explainers.py
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from explain import load_explainers, save_explainers  # noqa: E402

ARTIFACTS = ROOT / "app" / "artifacts"


def main() -> None:
    artifact = joblib.load(ARTIFACTS / "model.joblib")
    pipeline = artifact["pipeline"]
    metadata = json.loads(
        (ARTIFACTS / "feature_metadata.json").read_text(encoding="utf-8"))
    background = pd.read_csv(ARTIFACTS / "background.csv")

    metadata.setdefault("versions", {})
    metadata["versions"]["cloudpickle"] = version("cloudpickle")
    metadata["versions"]["joblib"] = version("joblib")
    (ARTIFACTS / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")

    path = save_explainers(
        pipeline, background, metadata, ARTIFACTS / "explainers.joblib")

    # Reload immediately so a broken serialization fails at build time.
    shap_explainer, lime_bundle = load_explainers(path, pipeline, metadata)
    print(f"explainers written: {path} ({path.stat().st_size:,} bytes)")
    print(
        "loaded explainers: "
        f"{type(shap_explainer).__name__} + "
        f"{type(lime_bundle['explainer']).__name__}")
    print(f"cloudpickle: {metadata['versions']['cloudpickle']}")


if __name__ == "__main__":
    main()
