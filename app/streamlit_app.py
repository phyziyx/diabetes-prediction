"""Streamlit app: single-patient diabetes readmission risk + local explanations.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from explain import (  # noqa: E402
    build_lime_explainer,
    compare_methods,
    display_name,
    lime_local,
    make_bar_figure,
    make_shap_explainer,
    shap_local,
)

ARTIFACTS = APP_DIR / "artifacts"
THRESHOLD = 0.5

st.set_page_config(
    page_title="Diabetes Readmission Explainer",
    page_icon="🏥",
    layout="wide",
)


@st.cache_resource
def load_assets():
    artifact = joblib.load(ARTIFACTS / "model.joblib")
    metadata = json.loads(
        (ARTIFACTS / "feature_metadata.json").read_text(encoding="utf-8"))
    background = pd.read_csv(ARTIFACTS / "background.csv")
    examples = pd.read_csv(ARTIFACTS / "examples.csv")

    mlflow_path = ARTIFACTS / "mlflow_metadata.json"
    mlflow_metadata = (
        json.loads(mlflow_path.read_text(encoding="utf-8"))
        if mlflow_path.exists() else {}
    )

    pipeline = artifact["pipeline"]
    shap_explainer = make_shap_explainer(pipeline)
    lime_bundle = build_lime_explainer(pipeline, background, metadata)
    return (
        artifact, metadata, background, examples, shap_explainer, lime_bundle,
        mlflow_metadata,
    )


(
    artifact,
    metadata,
    background,
    examples,
    shap_explainer,
    lime_bundle,
    mlflow_metadata,
) = load_assets()
pipeline = artifact["pipeline"]
feature_columns = metadata["feature_columns"]

GROUPS = {
    "Demographics": ["age", "gender", "race"],
    "Visit information": [
        "time_in_hospital", "admission_type", "discharge_group",
        "admission_source", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency",
        "number_inpatient", "number_diagnoses",
    ],
    "Diagnoses and labs": [
        "diag_1_group", "diag_2_group", "diag_3_group",
        "max_glu_serum_ord", "A1Cresult_ord",
    ],
    "Medications and plan": [
        col for col in feature_columns
        if col.endswith("_ord")
        and col not in {"max_glu_serum_ord", "A1Cresult_ord"}
    ],
}
_assigned = {col for cols in GROUPS.values() for col in cols}
GROUPS["Other"] = [col for col in feature_columns if col not in _assigned]

HELP = {
    "age": "Age band midpoint in years (5-95).",
    "time_in_hospital": "Number of days in hospital (1-14).",
    "num_lab_procedures": "Number of lab tests during the visit.",
    "num_procedures": "Number of procedures during the visit.",
    "num_medications": "Number of distinct medications.",
    "number_outpatient": "Outpatient visits in the previous year.",
    "number_emergency": "Emergency visits in the previous year.",
    "number_inpatient": "Inpatient visits in the previous year.",
    "number_diagnoses": "Number of diagnoses on the record.",
    "max_glu_serum_ord": "0 = none, 1 = normal, 2 = >200, 3 = >300.",
    "A1Cresult_ord": "0 = none, 1 = normal, 2 = >7%, 3 = >8%.",
    "change_ord": "0 = no medication change, 1 = medication changed.",
    "diabetesMed_ord": "0 = no diabetes medication, 1 = yes.",
}


def default_value(col: str):
    if col in metadata["numeric"]:
        meta = metadata["numeric"][col]
        return int(meta["default"]) if meta["integer"] else float(meta["default"])
    return str(metadata["categorical"][col]["default"])


for _col in feature_columns:
    st.session_state.setdefault(f"in_{_col}", default_value(_col))


def load_example() -> None:
    choice = st.session_state.get("example_choice", "Custom")
    if choice == "Custom":
        return
    index = int(choice.split(" ")[-1]) - 1
    row = examples.iloc[index]
    for col in feature_columns:
        if col in metadata["numeric"]:
            meta = metadata["numeric"][col]
            value = int(row[col]) if meta["integer"] else float(row[col])
        else:
            value = str(row[col])
        st.session_state[f"in_{col}"] = value


def build_row() -> pd.DataFrame:
    values = {}
    for col in feature_columns:
        value = st.session_state[f"in_{col}"]
        if col in metadata["numeric"]:
            meta = metadata["numeric"][col]
            value = int(value) if meta["integer"] else float(value)
        values[col] = value
    return pd.DataFrame([values], columns=feature_columns)


def validate_row(row: pd.DataFrame) -> list[str]:
    errors = []
    numeric_cols = list(metadata["numeric"].keys())
    categorical_cols = list(metadata["categorical"].keys())

    for col in numeric_cols:
        if not np.isfinite(pd.to_numeric(row.at[0, col], errors="coerce")):
            errors.append(f"{display_name(col)} must be a number.")
    for col in categorical_cols:
        allowed = metadata["categorical"][col]["categories"]
        if row.at[0, col] not in allowed:
            errors.append(f"{display_name(col)} must be one of {allowed}.")
    return errors


def summary_text(probability: float, shap_values: pd.Series) -> str:
    if probability < 0.10:
        level = "low"
    elif probability < 0.30:
        level = "moderate"
    else:
        level = "high"
    top = shap_values.abs().nlargest(3).index
    drivers = []
    for feature in top:
        direction = "raised" if shap_values[feature] > 0 else "lowered"
        drivers.append(f"{display_name(feature).lower()} ({direction} the estimate)")
    return (
        f"The model estimates a **{probability:.1%}** chance of readmission "
        f"within 30 days. Under the app's {THRESHOLD:.0%} cutoff, that is a "
        f"**{level}** risk. The strongest factors for this patient were: "
        + ", ".join(drivers)
        + ". These are model-based clues, not medical advice."
    )


def feature_table(values: pd.Series, value_label: str) -> pd.DataFrame:
    top = values.abs().nlargest(10).index
    return pd.DataFrame({
        "Feature": [display_name(feature) for feature in top],
        value_label: [float(values[feature]) for feature in top],
        "Direction": [
            "increases risk" if values[feature] > 0 else "decreases risk"
            for feature in top
        ],
    })


st.title("Diabetes readmission risk explainer")
st.caption(
    "Single-patient demo: XGBoost prediction with SHAP and LIME local "
    "explanations. Educational use only - not a clinical tool."
)

with st.sidebar:
    st.header("Model")
    st.write(f"**{metadata['model_name']}** logistic-link boosted trees")
    metrics = metadata["metrics"]
    st.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.3f}")
    st.metric("Test PR-AUC", f"{metrics['test_pr_auc']:.3f}")
    st.caption(
        f"Trained on {metrics['train_rows']:,} rows; tested on "
        f"{metrics['test_rows']:,}. Positive rate "
        f"{metrics['positive_rate']:.1%}."
    )
    st.divider()
    st.write(f"Decision threshold: **{THRESHOLD:.0%}**")
    with st.expander("Package versions"):
        st.json(metadata["versions"])
    if mlflow_metadata:
        with st.expander("MLflow lineage"):
            st.write(
                f"Run: `{mlflow_metadata.get('xgboost_run_id', 'unknown')}`")
            st.write(
                "Registered model: "
                f"`{mlflow_metadata.get('registered_model', 'unknown')}` "
                f"v{mlflow_metadata.get('model_version', '?')} "
                f"(alias `{mlflow_metadata.get('alias', '?')}`)")
            st.caption(
                "Lineage only - the app loads the committed artifact and "
                "does not contact MLflow.")
    st.divider()
    st.caption(
        "SHAP values are in log-odds (raw margin); LIME weights are in "
        "probability space. Directions are comparable, magnitudes are not."
    )

options = ["Custom"] + [
    f"Example {int(example_id)}" for example_id in examples["example_id"]
]
st.selectbox(
    "Load an example patient",
    options,
    key="example_choice",
    on_change=load_example,
    help="Choose an example to prefill every input. Edit any value afterwards.",
)

with st.form("patient_form"):
    for group, cols in GROUPS.items():
        if not cols:
            continue
        with st.expander(group, expanded=(group == "Demographics")):
            for col in cols:
                key = f"in_{col}"
                label = display_name(col)
                help_text = HELP.get(col)
                if col in metadata["numeric"]:
                    meta = metadata["numeric"][col]
                    if meta["integer"]:
                        st.number_input(
                            label,
                            min_value=int(meta["min"]),
                            max_value=int(meta["max"]),
                            step=1,
                            key=key,
                            help=help_text,
                        )
                    else:
                        st.number_input(
                            label,
                            min_value=float(meta["min"]),
                            max_value=float(meta["max"]),
                            step=float(meta["step"]),
                            format="%.2f",
                            key=key,
                            help=help_text,
                        )
                else:
                    st.selectbox(
                        label,
                        options=metadata["categorical"][col]["categories"],
                        key=key,
                        help=help_text,
                    )
    submitted = st.form_submit_button(
        "Explain this prediction", type="primary", width="stretch")

if submitted:
    row = build_row()
    errors = validate_row(row)
    if errors:
        for error in errors:
            st.error(error)
    else:
        with st.spinner("Computing prediction, SHAP and LIME explanations..."):
            probability = float(pipeline.predict_proba(row)[0, 1])
            shap_result = shap_local(
                pipeline, row, shap_explainer, metadata)
            lime_result = lime_local(pipeline, row, lime_bundle)
            agreement = compare_methods(
                shap_result["values"], lime_result["values"])

        st.subheader("Prediction")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("P(readmission within 30 days)", f"{probability:.1%}")
        col2.metric("P(no readmission)", f"{1 - probability:.1%}")
        col3.metric(
            "Predicted class",
            "Readmitted" if probability >= THRESHOLD else "Not readmitted",
        )
        col4.metric("Decision threshold", f"{THRESHOLD:.0%}")
        st.progress(min(max(probability, 0.0), 1.0))
        st.info(summary_text(probability, shap_result["values"]))

        with st.expander(
            "In plain language: what this means (and what it does not)",
            expanded=True,
        ):
            st.markdown(
                "- **What this is:** the model's estimate of this patient's "
                "chance of readmission within 30 days, based on patterns in "
                "historical hospital records.\n"
                "- **What the factors mean:** the charts show which details "
                "pushed the estimate up or down. They describe the model, "
                "not what caused the readmission.\n"
                "- **How certain it is:** the model is uncertain. At this "
                "cutoff, only about 1 in 8 flagged patients is actually "
                "readmitted, and many readmissions are missed.\n"
                "- **Why the methods can disagree:** LIME and SHAP look at "
                "the model differently; their agreement for this patient is "
                "shown in the Agreement tab.\n"
                "- **Important:** this is an educational demo, not a diagnosis "
                "or medical advice. A clinician should always make care "
                "decisions."
            )

        tab_overview, tab_shap, tab_lime, tab_diag, tab_agree, tab_about = st.tabs([
            "Overview", "SHAP", "LIME", "Diagnostics", "Agreement", "About",
        ])

        with tab_overview:
            st.write(
                "The table below lists the features that moved this patient's "
                "model output most, from SHAP. Positive values push the "
                "log-odds of readmission up; negative values push them down.")
            st.dataframe(
                feature_table(shap_result["values"], "SHAP value (log-odds)"),
                width="stretch",
                hide_index=True,
            )

        with tab_shap:
            fig = make_bar_figure(
                shap_result["values"],
                title="SHAP local explanation",
                xlabel="SHAP value (log-odds)",
            )
            st.pyplot(fig, width="stretch")
            st.caption(
                "Scale: log-odds (raw margin). A positive value increases "
                "the model's log-odds of readmission; a negative value "
                "decreases it.")
            st.dataframe(
                feature_table(shap_result["values"], "SHAP value (log-odds)"),
                width="stretch",
                hide_index=True,
            )

        with tab_lime:
            fig = make_bar_figure(
                lime_result["values"],
                title="LIME local explanation",
                xlabel="LIME weight (probability)",
            )
            st.pyplot(fig, width="stretch")
            st.caption(
                "Scale: probability. A positive weight increases the local "
                "predicted probability of readmission; a negative weight "
                "decreases it.")
            st.dataframe(
                feature_table(lime_result["values"], "LIME weight"),
                width="stretch",
                hide_index=True,
            )

        with tab_diag:
            st.subheader("LIME diagnostics")
            lime_diag = pd.DataFrame({
                "Diagnostic": [
                    "Local weighted R-squared",
                    "Black-box P(readmit)",
                    "Local surrogate P(readmit)",
                    "Absolute difference",
                ],
                "Value": [
                    lime_result["weighted_r2"],
                    lime_result["blackbox_prob"],
                    lime_result["local_surrogate_prob"],
                    abs(lime_result["blackbox_prob"]
                        - lime_result["local_surrogate_prob"]),
                ],
            })
            st.dataframe(
                lime_diag, width="stretch", hide_index=True,
                column_config={
                    "Value": st.column_config.NumberColumn(format="%.6f"),
                },
            )
            st.caption(
                "LIME's weighted R-squared measures how well the local ridge "
                "fits the sampled neighbourhood; higher is better.")

            st.subheader("SHAP diagnostics")
            st.markdown(f"**Output scale:** {shap_result['scale']}")
            shap_diag = pd.DataFrame({
                "Diagnostic": [
                    "Baseline (expected value)",
                    "Reconstructed model output",
                    "Model output",
                    "Absolute reconstruction error",
                    "Reconstructed probability",
                    "Black-box probability",
                    "Probability-space error",
                ],
                "Value": [
                    shap_result["baseline"],
                    shap_result["reconstructed"],
                    shap_result["model_output"],
                    shap_result["abs_error"],
                    shap_result["reconstructed_prob"],
                    shap_result["blackbox_prob"],
                    shap_result["prob_abs_error"],
                ],
            })
            st.dataframe(shap_diag, width="stretch", hide_index=True)
            st.caption(
                "SHAP reconstructs the model output as baseline + sum of SHAP "
                "values. The error should be near zero (floating-point noise).")

        with tab_agree:
            st.subheader("Top-3 feature agreement")
            col1, col2 = st.columns(2)
            col1.metric(
                "Top-3 agreement",
                f"{agreement['top3_agreement']:.2f}",
                f"{len(agreement['shared'])}/3 shared",
            )
            if agreement["directional_agreement"] is None:
                col2.metric("Directional agreement", "N/A")
            else:
                col2.metric(
                    "Directional agreement",
                    f"{agreement['directional_agreement']:.2f}",
                )

            st.write(f"SHAP top-3: {', '.join(display_name(f) for f in agreement['shap_top3'])}")
            st.write(f"LIME top-3: {', '.join(display_name(f) for f in agreement['lime_top3'])}")
            st.write(
                "Shared top-3: "
                + (", ".join(display_name(f) for f in agreement["shared"])
                   if agreement["shared"] else "none"))
            st.caption(
                "Rankings use this patient's absolute local SHAP/LIME values.")

            if agreement["direction_table"].empty:
                st.info(
                    "No shared top-3 feature has a non-zero effect in both "
                    "methods, so directional agreement is not meaningful.")
            else:
                direction = agreement["direction_table"].copy()
                direction["feature"] = direction["feature"].map(display_name)
                st.dataframe(direction, width="stretch", hide_index=True)

            st.caption(
                "Both methods explain the same XGBoost P(readmission): LIME "
                "in probability space and SHAP in log-odds. Directions are "
                "comparable because the sigmoid link is monotonic; "
                "magnitudes are not.")

        with tab_about:
            st.subheader("About this model")
            st.write(
                "The model estimates the probability that a patient is "
                "readmitted within 30 days, using hospital visit data. It "
                "is a demonstration project, not a clinical tool.")
            st.write(
                "**Method:** XGBoost on 37 cleaned input features; "
                "preprocessing (imputation, scaling, one-hot encoding) is "
                "inside the model pipeline. Hyperparameters were selected "
                "by randomized search with cross-validation on the training "
                "split.")
            st.write(
                f"**Held-out test metrics:** ROC-AUC "
                f"{metrics['test_roc_auc']:.3f}, PR-AUC "
                f"{metrics['test_pr_auc']:.3f}, accuracy at 0.5 "
                f"{metrics['test_accuracy']:.3f}.")
            st.write("**Limitations**")
            st.markdown(
                "- Explanations describe the model, not cause and effect.\n"
                "- Predictions are uncertain: most flagged patients are not "
                "readmitted, and many readmissions are missed.\n"
                "- LIME is local, sampling-based and can vary between runs.\n"
                "- SHAP values are log-odds; categorical one-hot effects are "
                "combined back to the original inputs.\n"
                "- The data are historical U.S. hospital records (1999-2008), "
                "one visit per patient, with some fields dropped or imputed.\n"
                "- This app is not clinically validated and must not be used "
                "for real care decisions."
            )
