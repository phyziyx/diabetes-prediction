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
    "background.csv": "Training sample used offline to build the LIME explainer stored in explainers.joblib.",
    "examples.csv": "De-identified example patients loaded by the Streamlit form.",
    "explainers.joblib": "Cloudpickle-serialized SHAP TreeExplainer and LIME TabularExplainer loaded at inference; never fitted at request time.",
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
            "shap": "shap.TreeExplainer is loaded from explainers.joblib at app startup.",
            "lime": "LimeTabularExplainer is loaded from explainers.joblib; prediction closures are rebuilt against model.joblib and feature_metadata.json.",
            "serialization": "cloudpickle, because LIME stores a locally defined kernel function.",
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
