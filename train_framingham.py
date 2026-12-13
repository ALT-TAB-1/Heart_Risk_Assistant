"""Train and cross-validate the patient-input Framingham-style model."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from heart_risk.model import (
    FEATURES,
    RISK_BAND_RECALL_TARGETS,
    make_calibrated_model,
    make_model,
    risk_band_thresholds,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "framingham_heart_study.csv"
MODEL_PATH = PROJECT_ROOT / "ml" / "framingham_model.joblib"
METRICS_PATH = PROJECT_ROOT / "ml" / "framingham_metrics.json"
SEED = 42
MINIMUM_CV_RECALL = 0.70


def evaluate_nested_cv(
    X: pd.DataFrame, y: pd.Series
) -> dict[str, object]:
    """Evaluate threshold selection on outer folds, selecting only from inner OOF scores."""
    outer_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_probabilities = [0.0] * len(y)
    all_predictions = [0] * len(y)
    fold_metrics = []
    fold_thresholds = []

    for fold_number, (train_indices, test_indices) in enumerate(
        outer_folds.split(X, y), start=1
    ):
        X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
        y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
        inner_folds = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=SEED + fold_number
        )
        training_oof = cross_val_predict(
            make_calibrated_model(),
            X_train,
            y_train,
            cv=inner_folds,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        thresholds = risk_band_thresholds(y_train.to_numpy(), training_oof)

        model = make_calibrated_model().fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= thresholds["high"]).astype(int)
        for index, probability, prediction in zip(
            test_indices, probabilities, predictions
        ):
            all_probabilities[index] = float(probability)
            all_predictions[index] = int(prediction)

        fold_metrics.append(
            {
                "recall": float(recall_score(y_test, predictions)),
                "precision": float(precision_score(y_test, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, probabilities)),
            }
        )
        fold_thresholds.append(thresholds)
        print(
            f"Fold {fold_number}: recall={fold_metrics[-1]['recall']:.4f}, "
            f"precision={fold_metrics[-1]['precision']:.4f}, "
            f"high_threshold={thresholds['high']:.6f}"
        )

    pooled = {
        "recall": float(recall_score(y, all_predictions)),
        "precision": float(precision_score(y, all_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, all_probabilities)),
    }
    if pooled["recall"] < MINIMUM_CV_RECALL:
        raise RuntimeError(
            f"Nested CV recall {pooled['recall']:.4f} is below the "
            f"{MINIMUM_CV_RECALL:.2f} minimum"
        )

    mean = {
        metric: float(sum(fold[metric] for fold in fold_metrics) / len(fold_metrics))
        for metric in ("recall", "precision", "roc_auc")
    }
    cv_metrics: dict[str, object] = {
        **mean,
        "pooled": pooled,
        "folds": fold_metrics,
        "mean_moderate_threshold": float(
            sum(threshold["moderate"] for threshold in fold_thresholds)
            / len(fold_thresholds)
        ),
        "mean_high_threshold": float(
            sum(threshold["high"] for threshold in fold_thresholds)
            / len(fold_thresholds)
        ),
    }
    return cv_metrics


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    required = set(FEATURES) | {"TenYearCHD"}
    absent = required - set(data.columns)
    if absent:
        raise ValueError(f"Dataset is missing required columns: {sorted(absent)}")
    data = data.dropna(subset=["TenYearCHD"]).drop_duplicates().reset_index(drop=True)
    X = data[list(FEATURES)]
    y = data["TenYearCHD"].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("TenYearCHD must contain both binary classes 0 and 1")

    cv_metrics = evaluate_nested_cv(X, y)
    threshold_oof = cross_val_predict(
        make_calibrated_model(),
        X,
        y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    risk_thresholds = risk_band_thresholds(y.to_numpy(), threshold_oof)

    metrics = {
        "dataset_file": "data/raw/framingham_heart_study.csv",
        "dataset_source": "Unverified local input; provenance and license not provided.",
        "n": int(len(data)),
        "positive_cases": int(y.sum()),
        "positive_rate": float(y.mean()),
        "cv_folds": 5,
        "cv_seed": SEED,
        "class_weight": "balanced",
        "calibration": "sigmoid (5-fold internal calibration)",
        "threshold_selection": {
            "method": "nested cross-validated calibrated precision-recall curve",
            "minimum_recall_target": MINIMUM_CV_RECALL,
            "band_recall_targets": RISK_BAND_RECALL_TARGETS,
            "final_risk_band_thresholds": risk_thresholds,
        },
        "cv": cv_metrics,
    }

    calibrated_model = make_calibrated_model().fit(X, y)
    explanation_model = make_model().fit(X, y)
    joblib.dump(
        {
            "model": calibrated_model,
            "explainer": explanation_model,
            "features": list(FEATURES),
            "risk_thresholds": risk_thresholds,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
