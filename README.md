# Diabetes Readmission Risk Explainer

This project uses the **UCI Diabetes 130-US hospitals** dataset to predict
30-day readmission. It compares an interpretable logistic baseline with XGBoost
and LightGBM. It explains the selected XGBoost model with SHAP and LIME. It also
deploys a Streamlit app for one patient.

> Educational project only. This is not a medical device. Do not use it for real
> clinical decisions.

- **Project report:** [REPORT.md](REPORT.md)
- **Experiment record:** [experiments/experiment_log.md](experiments/experiment_log.md)
- **Deployment guide:** [DEPLOYMENT.md](DEPLOYMENT.md)

## Dataset

- Source: UCI Machine Learning Repository, *Diabetes 130-US hospitals for years
  1999-2008* (dataset ID 296).
- Expected raw file: `data/diabetic_data.csv`. This file is not committed.
- Raw data: 101,766 encounters.
- Cleaned data: 71,518 rows after the project keeps one encounter per patient.
- Input features after cleaning: 37.
- Target: readmission within 30 days. The positive rate is 8.8%.

## Notebook

`src/diabetes_prediction/script.ipynb` contains the full analysis:

- EDA and preprocessing. The steps include patient deduplication, diagnosis
  grouping, and ordinal coding of medication levels.
- Logistic-regression baseline, tuned XGBoost, and tuned LightGBM. All three use
  cross-validation.
- Global surrogate tree.
- Local SHAP and LIME explanations, diagnostics, and agreement.
- Plain-language interpretation and limitations.

## Streamlit app

`app/streamlit_app.py` accepts one patient profile. It validates the inputs and
shows:

- Predicted readmission probability and class.
- Local SHAP and LIME explanations as charts and tables.
- LIME diagnostics: weighted R2, black-box probability, and local-surrogate
  probability.
- SHAP diagnostics: baseline, reconstructed raw output, absolute error, and
  output scale.
- Top-3 feature agreement and directional agreement.
- A plain-language summary and limitations.

The app loads the fitted pipeline and the serialized SHAP/LIME explainers from
`app/artifacts/`. It does **not** retrain and does not need the raw dataset at
runtime.

### Run locally

```bash
uv sync
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

On macOS and Linux, use `.venv/bin/python`.

### Rebuild the deployment artifacts

```bash
.venv/Scripts/python.exe scripts/build_artifacts.py
```

This command writes:

- `app/artifacts/model.joblib`: fitted XGBoost pipeline.
- `app/artifacts/explainers.joblib`: cloudpickle-serialized SHAP and LIME
  explainers. The app loads this file.
- `app/artifacts/feature_metadata.json`: input ranges, categories, defaults,
  metrics, and package versions.
- `app/artifacts/background.csv`: training sample that the project uses to build
  the LIME explainer offline.
- `app/artifacts/examples.csv`: example patients for the app.

Then write the artifact manifest:

```bash
.venv/Scripts/python.exe scripts/write_manifest.py
```

`app/artifacts/MANIFEST.json` records SHA-256 checksums, artifact roles, package
versions, and the inference policy. The app loads artifacts and never retrains
them.

To rebuild only the explainer artifact from the existing model:

```bash
.venv/Scripts/python.exe scripts/build_explainers.py
.venv/Scripts/python.exe scripts/write_manifest.py
```

### Tests

```bash
.venv/Scripts/python.exe tests/test_deployment.py
```

## Experiment tracking and model registry (MLflow)

MLflow is a **development-only** dependency. It is in
`[dependency-groups].dev`. The deployed app does not import MLflow, and
`requirements.txt` does not include it.

```bash
uv sync
.venv/Scripts/python.exe scripts/train_and_log_mlflow.py
.venv/Scripts/python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The script logs three runs to the local SQLite tracking store:

- logistic baseline
- LightGBM comparison
- XGBoost final

The script registers the deployed XGBoost pipeline as
`diabetes-readmission-xgb` with the `champion` alias. It writes:

- `app/artifacts/mlflow_metadata.json`: run IDs, registered model version, and
  alias. The app sidebar shows this data. The app does not connect to MLflow at
  inference.
- `experiments/mlflow_runs.json`: committed summary of parameters and metrics.
- `app/artifacts/MANIFEST.json`: refreshed checksums, including the MLflow
  lineage file.

Git ignores the local MLflow stores (`mlruns/`, `mlartifacts/`, and
`mlflow.db`). The committed artifacts are the serving source of truth.

## Deploy to Streamlit Community Cloud

See [DEPLOYMENT.md](DEPLOYMENT.md) for the full checklist. In short:

1. Push this repository to GitHub. Make it **public**. The free Community Cloud
   tier requires a public repository.
2. Open <https://share.streamlit.io>. Create a new app and select the
   repository.
3. Set branch `master`, main file path `app/streamlit_app.py`, and Python `3.12`.
4. Streamlit installs `requirements.txt` from the repository root automatically.
5. Deploy the app. Then run the checklist in `DEPLOYMENT.md`.

## Project structure

```text
app/
  artifacts/            # committed model + explainers + metadata + manifest
  explain.py            # SHAP, LIME, diagnostics, agreement
  streamlit_app.py      # UI
experiments/
  experiment_log.md     # experiment record (searches, results, reproduction)
  mlflow_runs.json      # committed MLflow run summary
scripts/
  build_artifacts.py    # trains the deployment pipeline and writes artifacts
  build_explainers.py   # serializes SHAP/LIME explainers from the saved model
  train_and_log_mlflow.py  # local MLflow tracking + model registry
  write_manifest.py     # checksums + artifact policy
src/diabetes_prediction/
  data.py               # loading and cleaning
  pipeline.py           # preprocessing + XGBoost pipeline
  script.ipynb          # analysis notebook
tests/
  test_deployment.py    # artifact + Streamlit smoke tests
REPORT.md               # project report
DEPLOYMENT.md           # deployment checklist
requirements.txt        # Streamlit Community Cloud dependencies
```

## Limitations

- Explanations describe the model. They do not show cause and effect.
- Performance is modest: test ROC-AUC is about 0.64 and PR-AUC is about 0.15.
  Many predictions will be wrong.
- LIME is local and sampling-based. Results can vary between runs.
- SHAP values are log-odds. The project aggregates one-hot category effects back
  to the original inputs.
- The data are historical U.S. hospital records from 1999-2008. The project uses
  one visit per patient. Some fields are dropped or imputed.
- The app is not clinically validated.
