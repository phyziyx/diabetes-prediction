# Project Report: Explainable Diabetes Readmission Prediction

## Executive summary

This project predicts whether a patient will be readmitted within 30 days. It
uses the UCI *Diabetes 130-US hospitals* dataset. The project compares a
logistic-regression baseline with two boosted-tree models. XGBoost had the best
cross-validated ROC-AUC and is the selected model. A Streamlit app serves the
model. The app loads saved model and explainer artifacts. It produces SHAP and
LIME explanations, reports their diagnostics and agreement, and writes a
plain-language interpretation.

The main findings are:

- The cleaned dataset has 71,518 rows and 37 input features. The positive rate is
  8.8%, so the problem is strongly imbalanced.
- The selected XGBoost model has CV ROC-AUC 0.6575. In the notebook snapshot, the
  held-out test ROC-AUC is 0.6448 and PR-AUC is 0.1480. The committed deployment
  artifact gives test ROC-AUC 0.6440 and PR-AUC 0.1484.
- The performance gain over logistic regression is small (test ROC-AUC +0.008).
  Interpretability remains essential.
- Across 30 test observations, LIME weighted R2 averaged 0.389 (median 0.332).
  SHAP reconstructed the model output to floating-point precision (mean absolute
  error 7.7e-08).
- Top-3 feature agreement averaged 0.644. Directional agreement averaged 0.694
  (median 0.500). The explanations agree on the leading drivers, but not on fine
  ranking details.
- LIME seed stability: the top feature was stable in 5/5 seeds. The third-ranked
  feature varied. Mean pairwise top-3 Jaccard was 0.65.

## 1. Modeling workflow

### 1.1 Problem description

The task is binary classification. The model estimates the probability that a
patient is readmitted within 30 days of discharge (`readmitted == "<30"`). The
score can help staff prioritise follow-up, but it is not a diagnosis. The
positive class is rare, so accuracy is misleading. ROC-AUC, PR-AUC, precision,
recall, and F1 are more suitable.

### 1.2 Dataset characteristics

- Source: UCI Machine Learning Repository, *Diabetes 130-US hospitals for years
  1999-2008* (dataset ID 296).
- Raw data: 101,766 encounters and 50 columns.
- The project keeps the first encounter per patient, sorted by `encounter_id`.
  This step removes 30,248 duplicate encounters and leaves 71,518 rows.
- Target in the raw data: 11.2% of encounters are `<30`. After deduplication, the
  positive rate is 8.8% (6,293 positives).
- Final inputs: 37 features (29 numeric, 8 categorical). Examples include age,
  time in hospital, and counts of inpatient, emergency, and outpatient visits.
  Other examples are diagnosis count, diagnosis chapter groups, discharge
  destination, admission type and source, and ordinal medication levels.
- Missingness: `weight` (96.9%), `max_glu_serum` (94.8%), `A1Cresult` (83.3%),
  `medical_specialty` (49.1%), `payer_code` (39.6%), plus small amounts in race
  and diagnosis columns. The project dropped `weight`, `payer_code`, and
  `medical_specialty`. It treated glucose/A1C missingness as the "None" test
  category.

### 1.3 Preprocessing and leakage control

Preprocessing steps:

1. Remove identifiers, near-constant medication columns, and the three columns
   above with excessive missingness.
2. Convert `?` and `Unknown/Invalid` to explicit unknown categories.
3. Convert age bands to midpoints. Group ICD-9 diagnosis codes into clinical
   chapters.
4. Ordinal-code medication levels (`No/Down/Steady/Up`), `change`
   (`Ch` = changed), and `diabetesMed` (`Yes` = 1).
5. Impute and encode inside the model pipeline. Use median imputation and
   standardisation for numeric features. Use most-frequent imputation and
   one-hot encoding for categorical features.

Leakage control:

- The project creates the train/test split before it fits any model. The split is
  70/30 with `random_state=42`: 50,062 train rows and 21,456 test rows.
- The pipeline fits imputation, scaling, and one-hot encoding inside each
  cross-validation fold. The project never uses the test set to fit
  preprocessing.
- Patient deduplication happens before the split. One patient cannot appear in
  both train and test.
- The project chooses hyperparameters by cross-validation on the training split.
  It uses the test set only for the final evaluation and explanation study.
- The project selected the final model by CV ROC-AUC, not by test performance.

### 1.4 Model experiments and hyperparameter selection

All searches use 3-fold `StratifiedKFold` (`shuffle=True`, `random_state=12`)
and ROC-AUC.

**Logistic regression baseline.** The grid covers `C` {0.01, 0.1}, `l1_ratio`
{1, 0}, `solver=liblinear`, and numeric imputation {median, mean}. The selected
settings are `C=0.1`, L1 (`l1_ratio=1`), liblinear, and median imputation. CV
ROC-AUC is 0.6486.

**XGBoost.** `RandomizedSearchCV` uses 30 draws. The search covers tree count
(200-500), depth (2-5), learning rate (0.01-0.05), minimum child weight,
row/column subsampling, and L1/L2 regularisation. Class imbalance handling is
fixed: `scale_pos_weight = n_neg / n_pos`, `objective="binary:logistic"`,
`eval_metric="logloss"`, and `tree_method="hist"`. The selected deployment
configuration is `n_estimators=200`, `max_depth=5`, `learning_rate=0.01`,
`min_child_weight=5`, `subsample=0.7`, `colsample_bytree=0.6`, `reg_alpha=1`,
and `reg_lambda=1`. CV ROC-AUC is 0.6575.

**LightGBM.** The search uses the same protocol. It covers tree count (200-700),
leaves (7-63), depth (3, 5, unlimited), learning rate (0.01-0.1), minimum child
samples, subsampling (with `subsample_freq=1`), column sampling, and L1/L2
regularisation. The selected runs consistently favoured a low learning rate
(0.01), deeper trees, and strong regularisation. CV ROC-AUC is 0.6564.

### 1.5 Final predictive performance

Notebook snapshot on the held-out test set at threshold 0.5:

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Logistic | 0.6486 | 0.6371 | 0.1407 | 0.1242 | 0.5360 | 0.2017 | 0.6535 |
| XGBoost | 0.6575 | 0.6448 | 0.1480 | 0.1274 | 0.5457 | 0.2066 | 0.6578 |
| LightGBM | 0.6564 | 0.6480 | 0.1516 | 0.1314 | 0.5011 | 0.2083 | 0.6889 |

The majority-class (all-negative) accuracy is 0.9183. This value is higher than
every model's accuracy. Accuracy is therefore not the right headline metric. The
models trade some accuracy for the ability to rank and detect the minority class.
At this threshold, XGBoost catches about 55% of readmissions with a precision of
about 13%. Most flagged patients are not readmitted.

The MLflow reproduction runs used representative selected configurations. They
gave test ROC-AUC 0.6372, 0.6456, and 0.6440 for logistic, LightGBM, and XGBoost,
respectively. Small differences from the notebook snapshot reflect refitting and
randomized-search tie-breaking. The committed artifact and the MLflow
`xgboost-final` run both use test ROC-AUC 0.6440.

XGBoost was selected because it had the best **cross-validated** ROC-AUC. The
committed deployment artifact was fit by `scripts/build_artifacts.py`. It gives
test ROC-AUC 0.6440, PR-AUC 0.1484, accuracy 0.6604, precision 0.1276, recall
0.5411, and F1 0.2065. Small differences from the notebook snapshot come from
refitting the same configuration in the artifact build.

### 1.6 Accuracy versus interpretability

The black-box gain over logistic regression is small. XGBoost gains +0.009 CV
ROC-AUC and +0.008 held-out ROC-AUC, with a similar PR-AUC (0.148 vs 0.141). This
gain does not justify treating the model as a stand-alone decision maker. The
interpretable logistic model remains a strong baseline. The black box is
acceptable only with explanation tools, careful validation, and clinical
oversight.

## 2. Explainability findings

### 2.1 Implementation

- **SHAP:** The project applies `shap.TreeExplainer` to the selected tree model on
  the transformed feature matrix. Binary XGBoost produces contributions in
  **log-odds** (raw margin). The project aggregates one-hot contributions back to
  the original 37 inputs. The 88 encoded features become 37 interpretable
  features.
- **LIME:** `LimeTabularExplainer` uses a training background sample and
  integer-coded categorical features. A wrapper decodes sampled category codes
  back to labels before it calls the pipeline. Explanations are therefore in
  **probability space** and refer to raw input names.
- **Diagnostics:** LIME weighted R2 and the black-box/local-surrogate
  probabilities. SHAP baseline, reconstructed output, model output, absolute
  reconstruction error, and the explicit output scale.
- **Agreement:** Top-3 features by absolute local importance. The score is the
  overlap divided by three. Directional agreement uses shared features and
  compares only signs, because SHAP is log-odds and LIME is probability.
- **Global surrogate:** A depth-4 regression tree approximates the black box on
  the training probabilities. Train R2 is 0.799 and test R2 is 0.800. Agreement
  is 0.889 and 0.885.

### 2.2 Summary across 30 test observations (`SEED=12`)

| Metric | Mean | Median | Min | Max |
|---|---|---|---|---|
| LIME weighted R2 | 0.389 | 0.332 | 0.066 | 0.640 |
| LIME \|black-box - surrogate\| probability | 0.0333 | 0.0217 | 0.00044 | 0.128 |
| SHAP \|reconstruction error\| | 7.7e-08 | 6.0e-08 | 0 | 2.4e-07 |
| Top-3 feature agreement | 0.644 | 0.667 | 0.333 | 1.000 |
| Directional agreement | 0.694 | 0.500 | 0 | 1.000 |

SHAP additivity holds to floating-point precision. LIME fits are moderate. The
mean weighted R2 is 0.39, and the interquartile range includes weak fits. Top-3
agreement averages about two of three features. Directional agreement is 70%, but
the median is 50%. The ordering and sign of smaller features are unstable.

### 2.3 Representative cases

**High LIME fidelity with strong agreement (test position 2292).** LIME R2 is
0.608. Black-box probability is 0.633, and local surrogate probability is 0.610.
Both methods return the same top-3: discharge group, time in hospital, and number
inpatient. They agree on two of three directions. Discharge group dominates both
explanations (+0.433 log-odds and +0.154 probability weight). The only sign flip
is number inpatient (-0.054 vs +0.014), a small effect. No observation combined
perfect top-3 and perfect directional agreement. This row had the strongest
combination.

**Low LIME fidelity (test position 6773).** LIME R2 is 0.066, even though the
surrogate prediction is close to the black box (0.451 vs 0.472). SHAP's top
features are number diagnoses (-0.116), time in hospital (+0.101), and age
(-0.062). LIME's top features are time in hospital (+0.014), discharge group
(+0.011), and diabetesMed (+0.010). Only one feature overlaps. A low weighted R2
means the black box is locally nonlinear or interaction-heavy, so the weighted
ridge cannot follow it. A close point prediction therefore does not validate the
LIME weights.

**Substantial disagreement (test position 16863).** LIME R2 is 0.078. Top-3
agreement is 0.333, and directional agreement is 0.000. Only time in hospital
overlaps, with opposite signs (SHAP -0.070 vs LIME +0.018). SHAP ranks number
inpatient, time in hospital, and diabetesMed first. LIME ranks time in hospital,
discharge group, and race first. The probability sigmoid can compress or reverse
small apparent effects. LIME's local ridge can fit curvature in the sampled
neighbourhood. Correlated utilisation features receive credit differently.

### 2.4 LIME seed stability

For test position 60, the project compared five LIME runs (seeds 0-4):

- Top-1: discharge group in **5/5** runs, weights -0.089 to -0.077.
- Time in hospital appears in the top-3 in **5/5** runs (usually second).
- Third slot: number inpatient 3/5, number of lab procedures 1/5, number of
  medications 1/5.
- Mean pairwise top-3 Jaccard overlap: **0.65**.
- LIME R2 range: **0.294-0.353**.

The leading story is stable. The third-ranked feature and the exact ordering are
not stable. Small weights are sensitive to the random neighbourhood. Rank only
the top one or two features with confidence. Increase `num_samples` or average
LIME explanations across seeds to stabilise the tail.

### 2.5 Interpretation

The explanations are consistent on the main drivers: discharge destination,
prior inpatient use, and length of stay. They are not consistent on fine details.
SHAP is exact for the model output and deterministic. LIME is a local
approximation with moderate fidelity and sampling variability. Neither method is
causal. They explain the model's behaviour, not the clinical effect of an
intervention.

## 3. Application and deployment

### 3.1 Interface design

The Streamlit app accepts one patient profile with all 37 model inputs. The
inputs are in four expandable sections:

- Demographics (3): age, gender, race.
- Visit information (11): length of stay, admission and discharge details, prior
  use counts, and procedure counts.
- Diagnoses and labs (5): three diagnosis groups, glucose ordinal, and A1C
  ordinal.
- Medications and plan (18): diabetes medication levels, change flag, and
  diabetesMed flag.

Every input has a training-derived default (median or mode), range or category
validation, and help text. A "Load an example patient" selector fills a real test
patient. Users can edit any value. The form prevents invalid submissions.

The result view shows P(readmission), P(no readmission), the predicted class, and
the 0.5 threshold. It then shows:

- SHAP and LIME bar charts and tables, mapped to original feature names.
- LIME diagnostics: weighted R2, black-box probability, local-surrogate
  probability, and absolute difference.
- SHAP diagnostics: baseline, reconstructed output, model output, absolute
  reconstruction error, output scale (log-odds), and probability-space check.
- Top-3 and directional agreement for that patient.
- A plain-language interpretation and an explicit limitations section.

### 3.2 Deployment architecture and artifacts

```text
Streamlit UI (app/streamlit_app.py)
        |
        +-- cached artifact loader (@st.cache_resource)
        |       model.joblib (fitted pipeline)
        |       explainers.joblib (serialized SHAP + LIME explainers)
        |       feature_metadata.json (schema, defaults, metrics, versions)
        |       examples.csv (demo patients)
        |
        +-- SHAP TreeExplainer (loaded from explainers.joblib)
        +-- LimeTabularExplainer (loaded from explainers.joblib)
        |
        +-- explain.py: local SHAP, LIME, diagnostics, agreement
        |
        +-- plots and Streamlit tables
```

The app **does not train**. It calls `predict_proba` and the loaded explainers
only. No `.fit()` call exists in the inference path. The project builds the
deployment model and explainers offline with `scripts/build_artifacts.py`. Use
`scripts/build_explainers.py` for an existing model. The app does not need the raw
dataset at runtime.

Artifacts (committed):

| File | Role |
|---|---|
| `model.joblib` | Fitted preprocessing and XGBoost pipeline (547 KB) |
| `explainers.joblib` | Cloudpickle-serialized SHAP TreeExplainer and LIME TabularExplainer (1.5 MB) |
| `feature_metadata.json` | Input ranges, categories, defaults, metrics, and versions |
| `background.csv` | 500-row training sample used to build LIME offline |
| `examples.csv` | Three de-identified example patients |
| `mlflow_metadata.json` | Run IDs, registered model version, and alias (lineage only) |
| `MANIFEST.json` | SHA-256 checksums, roles, inference policy, and versions |

`MANIFEST.json` records the SHA-256 checksum of each artifact. It states that the
app only loads artifacts and never retrains.

### 3.3 Basic MLOps practices

- **Reproducible training:** `scripts/build_artifacts.py` rebuilds the model,
  metadata, background, and examples from the cleaned data.
- **Experiment records:** `experiments/experiment_log.md` records the search
  spaces, selected settings, model comparison, explanation evaluation, and
  reproduction commands. `experiments/mlflow_runs.json` is the committed summary
  of the MLflow runs. The notebook is the executable record.
- **Experiment tracking and model registry (MLflow):** A local SQLite-backed
  MLflow store logs three runs: logistic baseline, LightGBM comparison, and
  XGBoost final. Each run records parameters, metrics, tags (git commit,
  versions, split), and model artifacts. The project registers the deployed
  XGBoost pipeline as `diabetes-readmission-xgb` (version 1, alias `champion`).
  The app displays the run ID and model version from
  `app/artifacts/mlflow_metadata.json`. The app does **not** contact MLflow at
  inference. MLflow is a development dependency only.
- **Version pinning:** `requirements.txt` pins the inference stack.
  `pyproject.toml` and `uv.lock` pin the development environment, including
  MLflow.
- **Artifact integrity:** `MANIFEST.json` contains checksums. The test suite
  checks them and confirms that the model file does not change after a full app
  run.
- **Tests:** `tests/test_deployment.py` checks artifact loading, SHAP
  reconstruction, LIME diagnostics, and feature agreement. It also runs the
  Streamlit app with `streamlit.testing.v1.AppTest`.
- **Separation of concerns:** Training and export code is separate from the
  serving app. Raw data is excluded from the repository and is not needed at
  inference.
- **Documentation:** `README.md` and `DEPLOYMENT.md` describe local running,
  artifact rebuilding, deployment settings, and troubleshooting.

### 3.4 Deployment

Target: **Streamlit Community Cloud**.

- Repository: `phyziyx/diabetes-prediction` (public).
- Branch: `master`.
- Main file path: `app/streamlit_app.py`.
- Python: 3.12.
- Dependencies: `requirements.txt` at the repository root.
- Interface: Open <https://share.streamlit.io>. Create an app. Select the
  repository and the settings above. Deploy the app.

The repository now contains all prerequisites: public source, pinned
dependencies, saved artifacts with checksums, tests, and documentation. The final
deployment step is to create the app in the Streamlit Cloud dashboard. After
deployment, add the URL to this report and the README.

### 3.5 Deployment challenges and resolutions

1. **LIME expects numeric training data.** The project integer-coded categorical
   inputs for the background. It decodes them inside the prediction wrapper. The
   category order is in `feature_metadata.json`.
2. **SHAP works on encoded features.** The project aggregated one-hot
   contributions back to original inputs. Plots and agreement therefore use
   clinical feature names.
3. **Different explanation scales.** SHAP is log-odds and LIME is probability.
   Agreement compares signs only. The app labels both scales explicitly.
4. **Artifact and version compatibility.** `requirements.txt` pins the exact
   scikit-learn, XGBoost, SHAP, LIME, and cloudpickle versions that create the
   model and explainer pickles.
5. **LIME explainer serialization.** `LimeTabularExplainer` stores its similarity
   kernel as a locally defined function. `joblib` and pickle cannot serialize it.
   The project therefore saves both explainers with `cloudpickle` in
   `explainers.joblib`. The app loads the file at startup and never fits it
   during a request.
6. **MLflow serialization.** MLflow 3 defaults to skops for scikit-learn models.
   It rejected the fitted pipeline's `numpy.dtype`. The project switched the
   logger to pickle serialization for these trusted local artifacts. The SQLite
   tracking store also provides the model registry that a plain file store lacks.
7. **37-input form.** The project groups inputs and defaults them from training
   statistics. Example patients can prefill the form. Widgets and a final
   server-side check enforce validation.
8. **Free-tier resources.** The app installs only the inference stack. It does
   not install LightGBM, MLflow, Jupyter, or training tools. It caches the model
   and explainers and uses a modest LIME sample size.
9. **LIME randomness.** The project fixes seeds and measures seed stability. The
   app warns that LIME is approximate.
10. **Repository visibility.** Streamlit Community Cloud requires a public
    repository. The repository is public, and the deployment steps are
    documented.

## 4. Limitations and future work

- Performance is modest (test ROC-AUC about 0.64). Most flagged patients are not
  readmitted, and many readmissions are missed.
- The data are historical U.S. hospital records from 1999-2008. The project uses
  one visit per patient. Some fields are dropped or imputed. Results may not
  transfer.
- Explanations are model-specific and not causal.
- LIME is sampling-based. Only the leading features are stable.
- SHAP is exact for the model output. Its magnitudes are not comparable to LIME's
  probability weights.
- The app is an educational prototype and is not clinically validated.
- Future work: probability calibration, threshold selection, repeated LIME
  averaging, more explanation metrics, prediction logging and monitoring, drift
  checks, authentication, and a clinical validation study.

## 5. Reproducibility

```bash
uv sync
.venv/Scripts/python.exe scripts/build_artifacts.py
.venv/Scripts/python.exe tests/test_deployment.py
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

Key files:

- `src/diabetes_prediction/script.ipynb`: full analysis, experiments, 30-row
  explanation evaluation, and case analysis.
- `experiments/experiment_log.md`: audit-ready experiment record.
- `experiments/mlflow_runs.json`: committed MLflow run summary.
- `scripts/build_artifacts.py`: offline model and artifact builder.
- `scripts/build_explainers.py`: rebuilds `explainers.joblib` from an existing
  model without refitting.
- `scripts/train_and_log_mlflow.py`: local MLflow tracking and model registry.
- `scripts/write_manifest.py`: artifact checksums and inference policy.
- `app/streamlit_app.py` and `app/explain.py`: serving app.
- `app/artifacts/explainers.joblib`: serialized SHAP and LIME explainers.
- `app/artifacts/MANIFEST.json`: artifact checksums and inference policy.
- `tests/test_deployment.py`: artifact, explanation, and app smoke tests.
- `requirements.txt`, `pyproject.toml`, and `uv.lock`: pinned environments.
- `DEPLOYMENT.md`: deployment checklist and troubleshooting.
