"""Train and cross-validate the patient-input Framingham-style model."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from heart_risk.model import FEATURES, make_calibrated_model, make_model

DATA_PATH = Path("framingham_heart_study.csv")
MODEL_PATH = Path("framingham_model.joblib")
METRICS_PATH = Path("framingham_metrics.json")
SEED = 42


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    required = set(FEATURES) | {"TenYearCHD"}
    absent = required - set(data.columns)
    if absent:
        raise ValueError(f"Dataset is missing required columns: {sorted(absent)}")
    data = data.dropna(subset=["TenYearCHD"]).drop_duplicates()
    X = data[list(FEATURES)]
    y = data["TenYearCHD"].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("TenYearCHD must contain both binary classes 0 and 1")

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(
        make_calibrated_model(),
        X,
        y,
        cv=folds,
        scoring={
            "recall": "recall",
            "roc_auc": "roc_auc",
            "precision": "precision",
        },
        n_jobs=1,
    )
    metrics = {
        "dataset_file": DATA_PATH.name,
        "dataset_source": "Unverified local input; provenance and license not provided.",
        "n": int(len(data)),
        "positive_cases": int(y.sum()),
        "positive_rate": float(y.mean()),
        "cv_folds": 5,
        "cv_seed": SEED,
        "class_weight": "balanced",
        "calibration": "sigmoid (5-fold internal calibration)",
        "cv": {
            metric: float(scores[f"test_{metric}"].mean())
            for metric in ("recall", "roc_auc", "precision")
        },
    }

    calibrated_model = make_calibrated_model().fit(X, y)
    explanation_model = make_model().fit(X, y)
    joblib.dump(
        {
            "model": calibrated_model,
            "explainer": explanation_model,
            "features": list(FEATURES),
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
