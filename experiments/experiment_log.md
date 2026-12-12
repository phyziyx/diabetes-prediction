# Experiment Log: Diabetes Readmission Prediction

This file records the experiments behind the deployed model. The executable
record is `src/diabetes_prediction/script.ipynb`. The notebook contains code,
plots, and outputs. This log makes the settings and results easy to audit and
reproduce.

## Environment

- Python 3.12
- Package versions: scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0,
  shap 0.54.1, lime 0.2.0.1, cloudpickle 3.1.3, joblib 1.6.0, pandas 3.1.2,
  and numpy 2.5.5.
- Other versions: matplotlib 3.11.2 and streamlit 1.68.0. MLflow 3.18.1 is a
  development-only dependency.
- Dataset: UCI _Diabetes 130-US hospitals for years 1999-2008_ (ID 296),
  `data/diabetic_data.csv`.
- Raw rows: 101,766. After the project keeps the first encounter per patient:
  71,518.
- Input features after cleaning: 37 (29 numeric, 8 categorical).
- Target: readmission within 30 days (`readmitted == "<30"`). The positive rate is
  8.8%.
- Split: 70/30 hold-out with `random_state=42` (no stratify, matching the
  notebook). The split has 50,062 train rows and 21,456 test rows.
- Cross-validation: `StratifiedKFold(n_splits=3, shuffle=True,
random_state=12)`. Scoring is ROC-AUC.
- Model seed: 12.

## Preprocessing

- Drop identifiers (`encounter_id`, `patient_nbr`), `weight`, `payer_code`,
  `medical_specialty`, and seven near-constant medication columns.
- Map `"?"` and `Unknown/Invalid` to explicit unknown categories. Convert age
  bands to midpoints. Group ICD-9 diagnosis codes into clinical chapters.
- Ordinal-code diabetes medication levels (`No/Down/Steady/Up`), `change`
  (`Ch` = 1), and `diabetesMed` (`Yes` = 1).
- Inside the modelling pipeline, use median imputation and standard scaling for
  numeric features. Use most-frequent imputation and one-hot encoding for
  categorical features. The project does not fit preprocessing on the test set.

## Experiment 1: Logistic regression baseline

- Search: `C` in {0.01, 0.1}. `l1_ratio` in {1, 0}. `solver=liblinear`. Numeric
  imputer in {median, mean}.
- Selected: `C=0.1`, `l1_ratio=1` (L1), `solver=liblinear`, and median
  imputation.
- CV ROC-AUC: 0.6486.
- Held-out test: ROC-AUC 0.6371, PR-AUC 0.1407, precision 0.1242, recall 0.5360,
  F1 0.2017, and accuracy 0.6535.

## Experiment 2: XGBoost

- Search (`RandomizedSearchCV`, 30 draws):
  `n_estimators` {200, 300, 500}. `max_depth` {2, 3, 5}.
  `learning_rate` {0.01, 0.05}. `min_child_weight` {1, 5, 10}.
  `subsample` {0.7, 0.8, 1.0}. `colsample_bytree` {0.6, 0.8, 1.0}.
  `reg_lambda` {1, 5, 10}. `reg_alpha` {0, 0.1, 1}.
- Fixed: `scale_pos_weight = n_neg / n_pos`, `objective="binary:logistic"`,
  `eval_metric="logloss"`, and `tree_method="hist"`.
- Selected configuration used by the deployment artifact:
  `n_estimators=200`, `max_depth=5`, `learning_rate=0.01`,
  `min_child_weight=5`, `subsample=0.7`, `colsample_bytree=0.6`,
  `reg_lambda=1`, and `reg_alpha=1`.
- Notebook snapshot: CV ROC-AUC 0.6575. Test ROC-AUC 0.6448, PR-AUC 0.1480,
  precision 0.1274, recall 0.5457, F1 0.2066, and accuracy 0.6578.
- The committed deployment artifact was refit by `scripts/build_artifacts.py`
  with these settings. It gives test ROC-AUC 0.6440, PR-AUC 0.1484, accuracy
  0.6604, precision 0.1276, recall 0.5411, and F1 0.2065.

## Experiment 3: LightGBM

- Search (`RandomizedSearchCV`, 30 draws):
  `n_estimators` {200, 300, 500, 700}. `num_leaves` {7, 15, 31, 63}.
  `max_depth` {3, 5, -1}. `learning_rate` {0.01, 0.03, 0.05, 0.1}.
  `min_child_samples` {10, 20, 50, 100}. `subsample` {0.7, 0.8, 1.0}.
  `subsample_freq=1`. `colsample_bytree` {0.6, 0.8, 1.0}.
  `reg_lambda` {0, 1, 5, 10}. `reg_alpha` {0, 0.1, 1}.
- Fixed: `scale_pos_weight = n_neg / n_pos` and `objective="binary"`.
- Typical selected configuration: low learning rate (0.01), deeper trees
  (`max_depth` 5 or unlimited), `num_leaves` 31-63, strong regularisation
  (for example, `reg_lambda` 10), and subsampling (`subsample=0.8`,
  `subsample_freq=1`).
- Notebook snapshot: CV ROC-AUC 0.6564. Test ROC-AUC 0.6480, PR-AUC 0.1516,
  precision 0.1314, recall 0.5011, F1 0.2083, and accuracy 0.6889.

## Model comparison (notebook snapshot)

| Model    | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1     | Accuracy @ 0.5 |
| -------- | ---------- | ------------ | ----------- | --------- | ------ | ------ | -------------- |
| Logistic | 0.6486     | 0.6371       | 0.1407      | 0.1242    | 0.5360 | 0.2017 | 0.6535         |
| XGBoost  | 0.6575     | 0.6448       | 0.1480      | 0.1274    | 0.5457 | 0.2066 | 0.6578         |
| LightGBM | 0.6564     | 0.6480       | 0.1516      | 0.1314    | 0.5011 | 0.2083 | 0.6889         |

Majority-class (all-negative) accuracy is 0.9183. Accuracy alone is therefore not
a useful selection metric for this 8.8%-positive problem.

## Final model selection

XGBoost was selected by **cross-validated** ROC-AUC. The scores are 0.6575 for
XGBoost, 0.6564 for LightGBM, and 0.6486 for logistic. LightGBM had a slightly
higher held-out ROC-AUC in this snapshot. The project did not use the test set for
model selection. The difference between the two boosted models is small. XGBoost
was chosen for its slightly better CV score and is the model that the Streamlit
app serves.

## Explanation evaluation (30 random test observations, SEED=12)

| Metric                                     | Mean    | Median  | Min     | Max     |
| ------------------------------------------ | ------- | ------- | ------- | ------- |
| LIME weighted R2                           | 0.389   | 0.332   | 0.066   | 0.640   |
| LIME \|black-box - surrogate\| probability | 0.0333  | 0.0217  | 0.00044 | 0.128   |
| SHAP \|reconstruction error\|              | 7.7e-08 | 6.0e-08 | 0       | 2.4e-07 |
| Top-3 feature agreement                    | 0.644   | 0.667   | 0.333   | 1.0     |
| Directional agreement                      | 0.694   | 0.500   | 0       | 1.0     |

Representative cases (see notebook Step 1.9):

- Position 2292: high LIME R2 (0.608), identical top-3, directional agreement
  0.67.
- Position 6773: lowest LIME R2 (0.066). Only one of the three top features is
  shared.
- Position 16863: lowest directional agreement (0.00). Only one top-3 feature is
  shared, and its sign is opposite.

LIME seed stability (position 60, seeds 0-4): top-1 discharge group 5/5. Time in
hospital is in the top-3 5/5. The third feature varies. Mean pairwise top-3
Jaccard is 0.65. LIME R2 ranges from 0.294 to 0.353.

## MLflow tracking and model registry

MLflow is a development-only dependency (`[dependency-groups].dev`, version
3.18.1). The serving app does not import it. `requirements.txt` excludes it.

- Tracking URI: `sqlite:///mlflow.db` (local, ignored by git).
- Experiment: `diabetes-readmission`.
- Runs:
  - `logistic-baseline`: test ROC-AUC 0.6372
  - `lightgbm-comparison`: test ROC-AUC 0.6456
  - `xgboost-final`: test ROC-AUC 0.6440. Run ID
    `61d3c3fdc66e49d084eb850604066685`.
- Registered model: `diabetes-readmission-xgb`, version **1**, alias
  `champion`, linked to the XGBoost run above.
- Committed lineage: `app/artifacts/mlflow_metadata.json`. Committed run
  summary: `experiments/mlflow_runs.json`.

Rebuild the tracking store with:

```bash
.venv/Scripts/python.exe scripts/train_and_log_mlflow.py
.venv/Scripts/python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Artifacts

Build the artifacts with:

```bash
.venv/Scripts/python.exe scripts/build_artifacts.py
```

- `app/artifacts/model.joblib`: fitted pipeline (no retraining at inference).
- `app/artifacts/explainers.joblib`: cloudpickle-serialized SHAP and LIME
  explainers loaded by the app.
- `app/artifacts/feature_metadata.json`: schema, defaults, metrics, and versions.
- `app/artifacts/background.csv`: LIME background sample used offline.
- `app/artifacts/examples.csv`: three demo patients.
- `app/artifacts/MANIFEST.json`: checksums, roles, and inference policy.

To rebuild only the explainer artifact from an existing model:

```bash
.venv/Scripts/python.exe scripts/build_explainers.py
.venv/Scripts/python.exe scripts/write_manifest.py
```

## Reproduction

```bash
uv sync
.venv/Scripts/python.exe scripts/build_artifacts.py
.venv/Scripts/python.exe tests/test_deployment.py
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

The notebook contains the full analysis and the 30-observation explanation
evaluation.
