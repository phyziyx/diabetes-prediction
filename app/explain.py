"""Local explanation utilities for the Streamlit deployment.

Functions operate on the fitted pipeline and the serialized explainers in
app/artifacts/. SHAP values are in log-odds (raw margin); LIME weights are in
probability space.
"""

from __future__ import annotations

from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402


def display_name(column: str) -> str:
    if column.endswith("_ord"):
        base = column[:-4].replace("_", " ").replace("-", " ")
        return f"{base.title()} (ordinal)"
    return column.replace("_", " ").capitalize()


def _original_feature_name(name: str, categorical_columns: list[str]) -> str:
    if name.startswith("num__"):
        return name[len("num__"):]
    if name.startswith("cat__"):
        rest = name[len("cat__"):]
        matches = [
            col for col in categorical_columns
            if rest.startswith(col + "_")
        ]
        return max(matches, key=len) if matches else rest
    return name


def _lime_feature_name(condition: str) -> str:
    for sep in ("=", "<", ">"):
        if sep in condition:
            return condition.split(sep, 1)[0].strip()
    return condition.strip()


def make_shap_explainer(pipeline):
    return shap.TreeExplainer(pipeline.named_steps["model"])


def shap_local(
    pipeline,
    row: pd.DataFrame,
    explainer,
    metadata: dict,
) -> dict:
    feature_columns = metadata["feature_columns"]
    categorical_columns = list(metadata["categorical"].keys())

    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    row = row[feature_columns]
    transformed = prep.transform(row)
    explanation = explainer(transformed)

    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[0, :, 1]
    else:
        values = values[0]

    encoded_names = list(prep.get_feature_names_out())
    mapped = [
        _original_feature_name(name, categorical_columns)
        for name in encoded_names
    ]
    shap_series = (
        pd.Series(values, index=mapped)
        .groupby(level=0).sum()
        .reindex(feature_columns, fill_value=0.0)
    )

    base_values = np.ravel(np.asarray(explanation.base_values))
    baseline = float(base_values[0])

    if model.__class__.__name__ == "XGBClassifier":
        model_output = float(model.predict(transformed, output_margin=True)[0])
        output_scale = "log-odds (XGBoost raw margin)"
    else:
        model_output = float(model.predict(transformed, raw_score=True)[0])
        output_scale = "log-odds (LightGBM raw score)"

    reconstructed = float(baseline + shap_series.sum())
    abs_error = abs(reconstructed - model_output)

    blackbox_prob = float(pipeline.predict_proba(row)[0, 1])
    reconstructed_prob = float(1 / (1 + np.exp(-reconstructed)))
    prob_abs_error = abs(reconstructed_prob - blackbox_prob)

    return {
        "values": shap_series,
        "top3": shap_series.abs().nlargest(3).index.tolist(),
        "baseline": baseline,
        "reconstructed": reconstructed,
        "model_output": model_output,
        "abs_error": abs_error,
        "scale": output_scale,
        "reconstructed_prob": reconstructed_prob,
        "blackbox_prob": blackbox_prob,
        "prob_abs_error": prob_abs_error,
    }


def _lime_config(metadata: dict) -> tuple[list[str], list[str], list[str], dict]:
    feature_columns = list(metadata["feature_columns"])
    categorical_columns = list(metadata["categorical"].keys())
    numeric_columns = [
        col for col in feature_columns if col not in categorical_columns
    ]
    categories = {
        col: metadata["categorical"][col]["categories"]
        for col in categorical_columns
    }
    return feature_columns, categorical_columns, numeric_columns, categories


def _encode_lime_frame(
    frame: pd.DataFrame,
    feature_columns: list[str],
    categorical_columns: list[str],
    categories: dict,
) -> pd.DataFrame:
    encoded = frame[feature_columns].copy()
    for col in categorical_columns:
        encoded[col] = encoded[col].map(
            {value: i for i, value in enumerate(categories[col])})
    return encoded


def make_lime_explainer(background: pd.DataFrame, metadata: dict):
    feature_columns, categorical_columns, _, categories = _lime_config(metadata)
    categorical_idx = [feature_columns.index(c) for c in categorical_columns]
    categorical_names = {
        feature_columns.index(col): categories[col]
        for col in categorical_columns
    }

    return LimeTabularExplainer(
        training_data=_encode_lime_frame(
            background, feature_columns, categorical_columns, categories
        ).to_numpy(dtype=float),
        feature_names=feature_columns,
        categorical_features=categorical_idx,
        categorical_names=categorical_names,
        class_names=["no readmission", "readmission"],
        mode="classification",
        discretize_continuous=False,
        random_state=12,
    )


def lime_bundle(pipeline, explainer, metadata: dict) -> dict:
    """Attach the prediction/encoding closures required by LIME."""
    feature_columns, categorical_columns, numeric_columns, categories = (
        _lime_config(metadata)
    )

    def encode(frame: pd.DataFrame) -> pd.DataFrame:
        return _encode_lime_frame(
            frame, feature_columns, categorical_columns, categories)

    def predict(values: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(values, columns=feature_columns)
        for col in categorical_columns:
            codes = frame[col].round().astype(int).clip(
                0, len(categories[col]) - 1)
            frame[col] = codes.map(dict(enumerate(categories[col])))
        for col in numeric_columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return pipeline.predict_proba(frame)

    return {
        "explainer": explainer,
        "encode": encode,
        "predict": predict,
        "feature_columns": feature_columns,
    }


def build_lime_explainer(
    pipeline,
    background: pd.DataFrame,
    metadata: dict,
) -> dict:
    """Build a LIME explainer and its prediction closures (offline use)."""
    return lime_bundle(
        pipeline, make_lime_explainer(background, metadata), metadata)


def save_explainers(
    pipeline,
    background: pd.DataFrame,
    metadata: dict,
    path: Path,
) -> Path:
    """Serialize the SHAP and LIME explainers used by the app.

    LIME stores a locally defined kernel function, so standard pickle/joblib
    cannot serialize it; cloudpickle is used instead. The payload also records
    the feature schema so a mismatched metadata file fails loudly.
    """
    payload = {
        "format_version": 1,
        "feature_columns": list(metadata["feature_columns"]),
        "shap_explainer": make_shap_explainer(pipeline),
        "lime_explainer": make_lime_explainer(background, metadata),
    }
    path = Path(path)
    with path.open("wb") as handle:
        cloudpickle.dump(payload, handle)
    return path


def load_explainers(
    path: Path,
    pipeline,
    metadata: dict,
) -> tuple:
    """Load the serialized SHAP/LIME explainers and rebuild LIME's closures."""
    path = Path(path)
    with path.open("rb") as handle:
        payload = cloudpickle.load(handle)
    if list(payload.get("feature_columns", [])) != list(
        metadata["feature_columns"]
    ):
        raise ValueError(
            "Saved explainers were built for a different feature schema.")
    return (
        payload["shap_explainer"],
        lime_bundle(pipeline, payload["lime_explainer"], metadata),
    )


def lime_local(
    pipeline,
    row: pd.DataFrame,
    bundle: dict,
    *,
    num_features: int = 10,
    num_samples: int = 1000,
) -> dict:
    feature_columns = bundle["feature_columns"]
    encoded = bundle["encode"](row[feature_columns]).to_numpy(dtype=float)[0]
    explanation = bundle["explainer"].explain_instance(
        encoded,
        bundle["predict"],
        num_features=num_features,
        num_samples=num_samples,
        labels=(1,),
    )

    weights = {}
    for condition, weight in explanation.as_list(label=1):
        name = _lime_feature_name(condition)
        if name in feature_columns:
            weights[name] = float(weight)

    weight_series = (
        pd.Series(weights, dtype=float)
        .reindex(feature_columns, fill_value=0.0)
    )

    return {
        "values": weight_series,
        "top3": weight_series.abs().nlargest(3).index.tolist(),
        "weighted_r2": float(explanation.score),
        "local_surrogate_prob": float(np.ravel(explanation.local_pred)[0]),
        "blackbox_prob": float(pipeline.predict_proba(row[feature_columns])[0, 1]),
    }


def compare_methods(shap_values: pd.Series, lime_values: pd.Series) -> dict:
    shap_top3 = shap_values.abs().nlargest(3).index.tolist()
    lime_top3 = lime_values.abs().nlargest(3).index.tolist()
    shared = [feature for feature in shap_top3 if feature in lime_top3]

    rows = []
    for feature in shared:
        shap_value = float(shap_values[feature])
        lime_value = float(lime_values[feature])
        if shap_value == 0 or lime_value == 0:
            continue
        rows.append({
            "feature": feature,
            "shap_logodds": shap_value,
            "lime_prob_weight": lime_value,
            "direction_match": bool(
                np.sign(shap_value) == np.sign(lime_value)),
        })

    direction_table = pd.DataFrame(rows)
    directional_agreement = (
        float(direction_table["direction_match"].mean())
        if not direction_table.empty else None
    )

    return {
        "shap_top3": shap_top3,
        "lime_top3": lime_top3,
        "shared": shared,
        "top3_agreement": len(shared) / 3,
        "direction_table": direction_table,
        "directional_agreement": directional_agreement,
    }


def make_bar_figure(
    values: pd.Series,
    *,
    title: str,
    xlabel: str,
    top_n: int = 10,
) -> plt.Figure:
    top = values.abs().nlargest(top_n).index
    ordered = values.reindex(top).sort_values()
    colors = ["#d62728" if value > 0 else "#1f77b4" for value in ordered]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(ordered) + 1.4))
    ax.barh(
        [display_name(feature) for feature in ordered.index],
        ordered.to_numpy(),
        color=colors,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig
