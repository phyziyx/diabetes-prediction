"""Data loading and cleaning for the diabetes readmission model."""

from __future__ import annotations

import numpy as np
import pandas as pd

DIABETES_MEDS_TO_DROP = [
    # near-constant in the full data (<=4 non-"No" values out of 101,766)
    "examide", "citoglipton", "acetohexamide", "troglitazone",
    "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

_AGE_MIDPOINTS = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85,
    "[90-100)": 95,
}

_MED_LEVELS = {"No": 0, "Down": 1, "Steady": 2, "Up": 3}

DIABETES_MEDS_ORDINAL = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "glipizide", "glyburide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "insulin",
    # fixed-dose combinations + rarely-used agents (kept, ordinal-coded)
    "glyburide-metformin", "glipizide-metformin", "tolbutamide",
    "tolazamide",
]


def _admission_type(t: int) -> str:
    if t == 1:
        return "emergency"
    if t == 2:
        return "urgent"
    if t == 3:
        return "elective"
    if t == 4:
        return "newborn"
    return "other_unknown"


def _discharge_group(d: int) -> str:
    if d in (1,):
        return "discharged_home"
    if d in (8, 6):
        return "home_with_services"
    if d in (2, 3, 4, 5, 10, 15, 16, 17, 22, 23, 24, 27, 28, 29, 30):
        return "transferred_or_other_facility"
    if d == 7:
        return "left_against_advice"
    if d in (9, 12):
        return "still_inpatient"
    if d in (11, 13, 14, 19, 20, 21, 25, 26):
        return "expired_or_hospice"
    return "other_unknown"


def _admission_source(s: int) -> str:
    if s in (1, 2, 3):
        return "referral"
    if s in (7, 8):
        return "emergency_room"
    if s in (4, 5, 6, 9, 10):
        return "transfer"
    if s in (11, 12, 13, 14):
        return "delivery"
    return "other_unknown"


def _diag_group(code) -> str:
    s = str(code).strip().upper()
    if s in ("", "NAN", "NAN?", "?"):
        return "missing"
    try:
        num = float(s)
    except ValueError:  # E/V codes
        return "other"
    if 390 <= num <= 459 or num == 785:
        return "circulatory"
    if 460 <= num <= 519 or num == 786:
        return "respiratory"
    if 520 <= num <= 579 or num == 787:
        return "digestive"
    if 250.0 <= num < 251.0:
        return "diabetes"
    if 800 <= num <= 999:
        return "injury"
    if 710 <= num <= 739:
        return "musculoskeletal"
    if 580 <= num <= 629 or num == 788:
        return "genitourinary"
    if 140 <= num <= 239:
        return "neoplasms"
    if 1 <= num <= 139:
        return "infectious"
    return "other"


def clean_diabetes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # target: readmission within 30 days
    df["readmit_30"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    # features: everything else...
    df = df.sort_values("encounter_id").drop_duplicates(
        "patient_nbr", keep="first")
    df = df.drop(columns=["encounter_id", "patient_nbr"])

    df = df.drop(columns=["weight", "payer_code", "medical_specialty"])
    df = df.drop(
        columns=[c for c in DIABETES_MEDS_TO_DROP if c in df.columns])

    df["race"] = df["race"].replace({"?": "unknown"})
    df["gender"] = df["gender"].replace({"Unknown/Invalid": "unknown"})
    df["age"] = df["age"].map(_AGE_MIDPOINTS).astype(int)
    df["admission_type"] = df["admission_type_id"].map(_admission_type)
    df["discharge_group"] = df["discharge_disposition_id"].map(
        _discharge_group)
    df["admission_source"] = df["admission_source_id"].map(
        _admission_source)
    df = df.drop(columns=[
        "admission_type_id", "discharge_disposition_id",
        "admission_source_id",
    ])

    for i in (1, 2, 3):
        df[f"diag_{i}_group"] = df[f"diag_{i}"].map(_diag_group)
    df = df.drop(columns=["diag_1", "diag_2", "diag_3"])

    df["max_glu_serum"] = df["max_glu_serum"].fillna("None")
    df["max_glu_serum_ord"] = df["max_glu_serum"].map(
        {"None": 0, "Norm": 1, ">200": 2, ">300": 3}).astype(int)

    df["A1Cresult"] = df["A1Cresult"].fillna("None")
    df["A1Cresult_ord"] = df["A1Cresult"].map(
        {"None": 0, "Norm": 1, ">7": 2, ">8": 3}).astype(int)
    df = df.drop(columns=["max_glu_serum", "A1Cresult"])

    for med in DIABETES_MEDS_ORDINAL:
        if med in df.columns:
            df[f"{med}_ord"] = df[med].map(_MED_LEVELS).astype(float)
            df = df.drop(columns=[med])
    for med, positive in {"change": "Ch", "diabetesMed": "Yes"}.items():
        df[f"{med}_ord"] = (df[med] == positive).astype(float)
        df = df.drop(columns=[med])

    df = df.reset_index(drop=True)
    df = df.astype({c: np.float64 for c in df.select_dtypes("number").columns})

    return df


def load_clean_data(path: str) -> pd.DataFrame:
    return clean_diabetes(pd.read_csv(path))
