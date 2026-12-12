"""Write app/artifacts/MANIFEST.json with checksums and artifact roles."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "app" / "artifacts"

ROLES = {
    "model.joblib": "Fitted scikit-learn/XGBoost pipeline used for inference. Load only; never retrained.",
    "feature_metadata.json": "Input schema (ranges, categories, defaults), test metrics and package versions.",
    "background.csv": "Training sample used to construct the LIME tabular explainer at startup.",
    "examples.csv": "De-identified example patients loaded by the Streamlit form.",
    "mlflow_metadata.json": "Run IDs, registered model version and alias for lineage (optional at inference).",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    metadata = json.loads(
        (ARTIFACTS / "feature_metadata.json").read_text(encoding="utf-8"))
    files = {}
    for name, role in ROLES.items():
        path = ARTIFACTS / name
        if not path.exists():
            continue
        files[name] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "role": role,
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": metadata["model_name"],
        "target": metadata["target"],
        "threshold": metadata["threshold"],
        "versions": metadata["versions"],
        "artifacts": files,
        "explainers": {
            "shap": "shap.TreeExplainer is constructed from model.joblib at app startup.",
            "lime": "LimeTabularExplainer is constructed from background.csv plus the categorical encoding in feature_metadata.json at app startup.",
        },
        "inference_policy": (
            "The app only loads these artifacts. It never calls fit() or "
            "runs hyperparameter search when serving a prediction."
        ),
    }

    path = ARTIFACTS / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    for name, info in files.items():
        print(f"  {name:24} {info['sha256'][:16]}... {info['bytes']:,} bytes")


if __name__ == "__main__":
    main()
