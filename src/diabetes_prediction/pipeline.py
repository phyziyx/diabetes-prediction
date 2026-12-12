"""Preprocessing and model construction for the diabetes readmission model."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# Hyperparameters selected by RandomizedSearchCV in the analysis notebook
# (CV ROC-AUC 0.6566 on the training split).
XGB_BEST_PARAMS = {
    "colsample_bytree": 0.6,
    "learning_rate": 0.01,
    "max_depth": 5,
    "min_child_weight": 5,
    "n_estimators": 200,
    "reg_alpha": 1,
    "reg_lambda": 1,
    "subsample": 0.7,
}


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = X.select_dtypes(include=["object", "str"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", categorical_steps, categorical),
    ])


def make_xgb_pipeline(
    X: pd.DataFrame,
    *,
    n_pos: int,
    n_neg: int,
    random_state: int = 12,
) -> Pipeline:
    params = dict(XGB_BEST_PARAMS)
    params.update({
        "scale_pos_weight": n_neg / n_pos,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": random_state,
    })
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("model", XGBClassifier(**params)),
    ])
