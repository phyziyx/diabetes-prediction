# Deployment guide: Streamlit Community Cloud

## Current status

The local app is complete and the smoke test passes. The Streamlit Community
Cloud app is not created yet. No live URL exists. Complete sections 1 through 3,
then sections 5 and 6. Section 4 is optional.

## 1. Prerequisites

- A GitHub repository that contains this project.
- A Streamlit Community Cloud account (<https://share.streamlit.io>).
- Python 3.12 for the app.
- A **public** GitHub repository for the free Community Cloud tier. If the
  repository is private, make it public or use another host, such as Hugging
  Face Spaces.

## 2. Check the project locally first

Run these commands from the repository root:

```bash
uv sync
.venv/Scripts/python.exe tests/test_deployment.py
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

These commands use the artifacts in `app/artifacts/`. They do not need `data/`.
`app/artifacts/explainers.joblib` must exist. The app loads it at startup.

Open the local URL. Load an example patient. Submit the form. Check that all
sections render without errors. `tests/test_deployment.py` also checks the
artifact checksums. It also checks that a full app run does not change
`model.joblib` (no retraining).

To rebuild the artifacts from source, download `data/diabetic_data.csv` first.
Then run:

```bash
.venv/Scripts/python.exe scripts/build_artifacts.py
.venv/Scripts/python.exe scripts/write_manifest.py
.venv/Scripts/python.exe tests/test_deployment.py
```

`build_artifacts.py` writes the model, metadata, LIME background, examples, and
the serialized `explainers.joblib`. To rebuild only the explainers from an
existing model, run:

```bash
.venv/Scripts/python.exe scripts/build_explainers.py
.venv/Scripts/python.exe scripts/write_manifest.py
```

## 3. Commit the deployment files

Commit the app, artifacts, scripts, source, tests, dependencies, and
documentation. Do **not** commit `data/`. Git ignores this directory, and the
app does not need it at runtime.

```bash
git add app scripts src tests experiments \
  requirements.txt pyproject.toml uv.lock .gitignore \
  README.md DEPLOYMENT.md REPORT.md REQUIREMENTS_CHECK.md
git commit -m "feat: deploy explainable Streamlit app with serialized explainers"
git push origin master
```

Check that the commit contains these artifact files:

- `app/artifacts/model.joblib`
- `app/artifacts/explainers.joblib`
- `app/artifacts/feature_metadata.json`
- `app/artifacts/background.csv`
- `app/artifacts/examples.csv`
- `app/artifacts/mlflow_metadata.json`
- `app/artifacts/MANIFEST.json`

## 4. MLflow (development only)

The app does not import MLflow. `requirements.txt` does not include it. To
recreate the local tracking store and register the model, run:

```bash
.venv/Scripts/python.exe scripts/train_and_log_mlflow.py
.venv/Scripts/python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

This command writes `mlflow.db`, `mlruns/`, and `mlartifacts/` locally. Git
ignores all three. It also refreshes `app/artifacts/mlflow_metadata.json`,
`app/artifacts/MANIFEST.json`, and `experiments/mlflow_runs.json`. It registers
`diabetes-readmission-xgb` with the `champion` alias. Commit
`app/artifacts/mlflow_metadata.json`, `app/artifacts/MANIFEST.json`, and
`experiments/mlflow_runs.json`. Do not commit the local MLflow stores.

## 5. Create the Streamlit app

1. Sign in at <https://share.streamlit.io>.
2. Click **Create app** or **New app**.
3. Select **Deploy a public app from GitHub**.
4. Repository: `phyziyx/diabetes-prediction`.
5. Branch: `master`.
6. Main file path: `app/streamlit_app.py`.
7. In advanced settings, set Python version to `3.12`.
8. Click **Deploy**.

Streamlit installs the pinned packages from `requirements.txt` at the repository
root.

## 6. Post-deployment checklist

- [ ] The app URL opens without a build error or an import error.
- [ ] The sidebar shows the model name and the test metrics.
- [ ] "Load an example patient" fills all 37 inputs.
- [ ] Submit shows both class probabilities and the predicted class.
- [ ] The SHAP tab renders a bar chart and a table.
- [ ] The LIME tab renders a bar chart and a table.
- [ ] The Diagnostics tab shows LIME weighted R2 and both probabilities.
- [ ] The Diagnostics tab shows the SHAP baseline, reconstructed output,
      absolute error, and output scale (log-odds).
- [ ] The Agreement tab shows both top-3 lists, the 0-1 agreement score, and the
      directional table.
- [ ] The About tab shows the limitations.
- [ ] Change one input. Submit the form again. Check that the result changes.
- [ ] The app works on a narrow viewport or a mobile viewport.

## 7. Troubleshooting

**`ModuleNotFoundError: explain`**
The app adds its own directory to `sys.path`. Make sure the main file path is
`app/streamlit_app.py`. Do not use a copy in another directory.

**Pickle or scikit-learn version error**
`requirements.txt` pins the versions that create `model.joblib` and
`explainers.joblib`. The pins include scikit-learn, XGBoost, SHAP, LIME, and
cloudpickle. If you rebuild the artifacts with different versions, rebuild them
in the same environment. Then update the pins.

**Memory limit exceeded**
The app installs only the libraries that it needs. If memory is still tight,
reduce `num_samples` in `lime_local(...)`. You can also run fewer LIME
explanations. Do not add Jupyter or LightGBM to `requirements.txt`.

**Artifact missing / `FileNotFoundError`**
Make sure the commit contains `app/artifacts/model.joblib`,
`app/artifacts/explainers.joblib`, `app/artifacts/feature_metadata.json`,
`app/artifacts/background.csv`, `app/artifacts/examples.csv`, and
`app/artifacts/MANIFEST.json`. Run `scripts/write_manifest.py` after you rebuild
artifacts.

**`Saved explainers were built for a different feature schema`**
Rebuild `explainers.joblib` after you change `feature_metadata.json`. Run
`scripts/build_explainers.py` and then `scripts/write_manifest.py`.

**No retraining at inference**
The app loads `model.joblib` and `explainers.joblib`. It only rebuilds LIME
prediction closures from `feature_metadata.json`. It never calls `fit()`. The
smoke test checks that the model file hash does not change after a full app run.

**App sleeps or cold-starts slowly**
This behavior is expected on the free tier. The first request after inactivity
can take tens of seconds. The app loads packages, the model, and the explainers
during this time.

**Repository cannot be selected on Streamlit Cloud**
The free tier requires a public GitHub repository. Make the repository public or
use another host.
