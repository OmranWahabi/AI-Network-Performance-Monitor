"""
Network Anomaly Detector - Model Training

Trains and evaluates an Isolation Forest model using network metrics.

Design goals:
- Keep a stable 8-feature schema.
- Train primarily on NORMAL traffic.
- Use robust preprocessing for different feature scales.
- Persist feature medians for real-time inference.
- Persist anomaly-score thresholds.
- Keep compatibility with network_monitor.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATASET_FILE = DATA_DIR / "network_metrics.csv"
MODEL_FILE = MODEL_DIR / "isolation_forest.joblib"
MEDIANS_FILE = MODEL_DIR / "feature_medians.csv"
CONFIG_FILE = MODEL_DIR / "model_config.json"


# ============================================================
# CANONICAL FEATURES
# ============================================================

MODEL_FEATURE_COLS = [
    "latency_ms",
    "packet_loss_pct",
    "packets_sent_rate",
    "packets_recv_rate",
    "bytes_sent_rate",
    "bytes_recv_rate",
    "throughput_tx_mbps",
    "throughput_rx_mbps",
]


# ============================================================
# MODEL PARAMETERS
# ============================================================

CONTAMINATION = 0.05
RANDOM_STATE = 42
N_ESTIMATORS = 300


# ============================================================
# UTILITIES
# ============================================================

def ensure_directories() -> None:
    """Create required directories."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate that all canonical features exist."""

    missing = [
        feature
        for feature in MODEL_FEATURE_COLS
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            "Dataset is missing required features: "
            + ", ".join(missing)
        )


def clean_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return a numeric dataframe containing only
    canonical features.

    Infinite values are converted to NaN.
    Missing values are filled using feature medians.
    """

    X = df[MODEL_FEATURE_COLS].copy()

    for column in MODEL_FEATURE_COLS:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    medians = X.median()

    X = X.fillna(medians)

    return X


def save_feature_medians(
    medians: pd.Series,
) -> None:
    """Persist feature medians for real-time inference."""

    result = pd.DataFrame(
        [medians.to_dict()]
    )

    result.to_csv(
        MEDIANS_FILE,
        index=False,
    )

    print(
        f"Saved feature medians to: "
        f"{MEDIANS_FILE}"
    )


def load_feature_medians() -> dict[str, float]:
    """Load persisted feature medians."""

    if not MEDIANS_FILE.exists():
        return {}

    try:
        df = pd.read_csv(
            MEDIANS_FILE
        )

    except Exception:
        return {}

    if df.empty:
        return {}

    row = df.iloc[0]

    result: dict[str, float] = {}

    for feature in MODEL_FEATURE_COLS:

        if feature in row.index:

            value = row[feature]

            if pd.notna(value):
                result[feature] = float(value)

    return result


# ============================================================
# MODEL
# ============================================================

def build_model() -> Pipeline:
    """
    Build the production Isolation Forest pipeline.

    RobustScaler prevents features with large numerical
    magnitudes from dominating smaller-scale features.
    """

    pipeline = Pipeline(
        steps=[
            (
                "scaler",
                RobustScaler(),
            ),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=N_ESTIMATORS,
                    contamination=CONTAMINATION,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return pipeline


def load_model() -> Any:
    """Load the trained model."""

    if not MODEL_FILE.exists():
        return None

    return joblib.load(
        MODEL_FILE
    )


# ============================================================
# MODEL VALIDATION
# ============================================================

def validate_model_features(
    clf: Any,
):
    """
    Verify that the trained model uses
    the canonical feature order.
    """

    if clf is None:
        raise ValueError(
            "No model provided."
        )

    if not hasattr(
        clf,
        "feature_names_in_",
    ):
        return False, []

    model_features = list(
        clf.feature_names_in_
    )

    expected_features = list(
        MODEL_FEATURE_COLS
    )

    return (
        model_features == expected_features,
        model_features,
    )


# ============================================================
# INFERENCE
# ============================================================

def _prepare_inference_frame(
    features: dict[str, Any],
    medians: dict[str, float] | None,
) -> pd.DataFrame:
    """Prepare a single feature row for inference."""

    values: dict[str, float] = {}

    medians = medians or {}

    for feature in MODEL_FEATURE_COLS:

        value = features.get(
            feature
        )

        try:

            if value is None:
                raise ValueError

            value = float(value)

            if not np.isfinite(value):
                raise ValueError

        except Exception:

            if feature in medians:
                value = medians[feature]

            else:
                value = 0.0

        values[feature] = value

    return pd.DataFrame(
        [values],
        columns=MODEL_FEATURE_COLS,
    )


def predict_from_features(
    features: dict[str, Any],
    clf: Any = None,
    medians: dict[str, float] | None = None,
):
    """
    Predict anomaly state.

    Returns:
        prediction,
        anomaly_score

    Score convention:
        larger value = more anomalous
    """

    if clf is None:
        clf = load_model()

    if clf is None:
        raise RuntimeError(
            "No trained model available."
        )

    X = _prepare_inference_frame(
        features,
        medians,
    )

    raw_prediction = int(
        clf.predict(X)[0]
    )

    raw_score = float(
        clf.decision_function(X)[0]
    )

    # IsolationForest:
    #
    # normal  -> positive decision score
    # anomaly -> negative decision score
    #
    # We invert it so that:
    #
    # larger anomaly_score = more anomalous

    anomaly_score = -raw_score

    prediction = (
        1
        if raw_prediction == -1
        else 0
    )

    return (
        prediction,
        anomaly_score,
    )


# ============================================================
# CONFIGURATION
# ============================================================

def load_model_config() -> dict[str, Any] | None:
    """Load model configuration."""

    if not CONFIG_FILE.exists():
        return None

    try:

        with open(
            CONFIG_FILE,
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)

    except Exception:

        return None


def determine_severity(
    anomaly_score: float | None,
    model_config: dict[str, Any] | None,
    consecutive_count: int = 0,
):
    """
    Convert anomaly score into application severity.

    Returns:
        NORMAL, WARNING or CRITICAL
    """

    if anomaly_score is None:
        return "NORMAL"

    if model_config is None:

        return (
            "CRITICAL"
            if anomaly_score >= 0.10
            else (
                "WARNING"
                if anomaly_score >= 0.0
                else "NORMAL"
            )
        )

    thresholds = model_config.get(
        "thresholds",
        {},
    )

    warning = float(
        thresholds.get(
            "warning",
            0.0,
        )
    )

    critical = float(
        thresholds.get(
            "critical",
            0.10,
        )
    )

    if anomaly_score >= critical:
        return "CRITICAL"

    if anomaly_score >= warning:
        return "WARNING"

    return "NORMAL"


# ============================================================
# THRESHOLDS
# ============================================================

def calculate_thresholds(
    normal_scores: np.ndarray,
) -> dict[str, float]:
    """
    Calculate anomaly thresholds from NORMAL
    training observations.

    Larger score means stronger anomaly.
    """

    normal_scores = np.asarray(
        normal_scores,
        dtype=float,
    )

    normal_scores = normal_scores[
        np.isfinite(normal_scores)
    ]

    if len(normal_scores) == 0:

        raise ValueError(
            "No valid normal scores available."
        )

    warning = float(
        np.percentile(
            normal_scores,
            95,
        )
    )

    critical = float(
        np.percentile(
            normal_scores,
            99,
        )
    )

    if critical <= warning:

        spread = max(
            abs(warning) * 0.25,
            0.01,
        )

        critical = (
            warning + spread
        )

    return {
        "normal": warning,
        "warning": warning,
        "critical": critical,
    }


# ============================================================
# TRAINING
# ============================================================

def train_model() -> None:

    ensure_directories()

    print()
    print("=" * 60)
    print("NETWORK ANOMALY DETECTOR")
    print("=" * 60)
    print()

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    if not DATASET_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: "
            f"{DATASET_FILE}"
        )

    df = pd.read_csv(
        DATASET_FILE
    )

    print(
        f"Dataset loaded: {len(df)} rows"
    )

    validate_dataset(df)

    print()
    print("Canonical features:")

    for feature in MODEL_FEATURE_COLS:
        print(
            f"- {feature}"
        )

    # --------------------------------------------------------
    # Identify normal and anomaly samples
    # --------------------------------------------------------

    if "is_anomaly" in df.columns:

        anomaly_labels = pd.to_numeric(
            df["is_anomaly"],
            errors="coerce",
        ).fillna(0)

        normal_mask = (
            anomaly_labels == 0
        )

        normal_df = df.loc[
            normal_mask
        ].copy()

        anomaly_df = df.loc[
            ~normal_mask
        ].copy()

    else:

        normal_df = df.copy()

        anomaly_df = pd.DataFrame()

    print()
    print(
        f"Normal samples available: "
        f"{len(normal_df)}"
    )

    print(
        f"Known anomaly samples: "
        f"{len(anomaly_df)}"
    )

    if len(normal_df) < 10:

        raise ValueError(
            "Not enough normal samples "
            "available for training."
        )

    # --------------------------------------------------------
    # Clean normal data
    # --------------------------------------------------------

    X_normal = clean_features(
        normal_df
    )

    # --------------------------------------------------------
    # Chronological train/test split
    # --------------------------------------------------------

    split_index = int(
        len(X_normal) * 0.80
    )

    if split_index <= 0:
        raise ValueError(
            "Training split is empty."
        )

    X_train = X_normal.iloc[
        :split_index
    ].copy()

    X_test_normal = X_normal.iloc[
        split_index:
    ].copy()

    print()
    print(
        f"Training normal rows: "
        f"{len(X_train)}"
    )

    print(
        f"Testing normal rows: "
        f"{len(X_test_normal)}"
    )

    # --------------------------------------------------------
    # Save training medians
    # --------------------------------------------------------

    medians = X_train.median()

    save_feature_medians(
        medians
    )

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    print()
    print(
        "Training IsolationForest..."
    )

    clf = build_model()

    clf.fit(
        X_train
    )

    # --------------------------------------------------------
    # Validate model schema
    # --------------------------------------------------------

    is_valid, model_features = (
        validate_model_features(clf)
    )

    if not is_valid:

        raise RuntimeError(
            "Model feature schema mismatch.\n"
            f"Expected: {MODEL_FEATURE_COLS}\n"
            f"Found: {model_features}"
        )

    print()
    print(
        "Model feature schema validated."
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    joblib.dump(
        clf,
        MODEL_FILE,
    )

    print(
        f"Saved model to: "
        f"{MODEL_FILE}"
    )

    # --------------------------------------------------------
    # Calculate thresholds
    # --------------------------------------------------------

    print()
    print(
        "Calculating anomaly thresholds..."
    )

    normal_scores = (
        -clf.decision_function(
            X_train
        )
    )

    thresholds = calculate_thresholds(
        normal_scores
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config = {
        "feature_cols": MODEL_FEATURE_COLS,
        "contamination": CONTAMINATION,
        "n_estimators": N_ESTIMATORS,
        "thresholds": thresholds,
        "training_date": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_samples": int(
            len(X_train)
        ),
        "normal_samples": int(
            len(normal_df)
        ),
        "known_anomaly_samples": int(
            len(anomaly_df)
        ),
        "model_type": (
            "RobustScaler + IsolationForest"
        ),
        "score_definition": (
            "anomaly_score = "
            "-IsolationForest.decision_function"
        ),
    }

    with open(
        CONFIG_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=2,
        )

    print(
        f"Saved model config to: "
        f"{CONFIG_FILE}"
    )

    # --------------------------------------------------------
    # Evaluation - normal traffic
    # --------------------------------------------------------

    print()
    print(
        "Evaluation:"
    )

    normal_test_scores = (
        -clf.decision_function(
            X_test_normal
        )
    )

    normal_pred = (
        normal_test_scores
        >= thresholds["warning"]
    ).astype(int)

    normal_false_positive_rate = (
        float(normal_pred.mean())
        if len(normal_pred)
        else 0.0
    )

    print(
        f"Normal test samples: "
        f"{len(X_test_normal)}"
    )

    print(
        f"Normal false-positive rate: "
        f"{normal_false_positive_rate:.3f}"
    )

    # --------------------------------------------------------
    # Evaluation - known anomalies
    # --------------------------------------------------------

    if len(anomaly_df) > 0:

        X_anomaly = clean_features(
            anomaly_df
        )

        anomaly_scores = (
            -clf.decision_function(
                X_anomaly
            )
        )

        anomaly_pred = (
            anomaly_scores
            >= thresholds["warning"]
        ).astype(int)

        anomaly_recall = (
            float(anomaly_pred.mean())
        )

        print(
            f"Known anomaly detection rate: "
            f"{anomaly_recall:.3f}"
        )

        # ----------------------------------------------------
        # Combined diagnostic metrics
        # ----------------------------------------------------

        y_true = np.concatenate(
            [
                np.zeros(
                    len(X_test_normal),
                    dtype=int,
                ),
                np.ones(
                    len(X_anomaly),
                    dtype=int,
                ),
            ]
        )

        y_pred = np.concatenate(
            [
                normal_pred,
                anomaly_pred,
            ]
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
        )

        print()
        print(
            "Combined diagnostic evaluation:"
        )

        print(
            f"Precision: {precision:.3f}"
        )

        print(
            f"Recall:    {recall:.3f}"
        )

        print(
            f"F1-score:  {f1:.3f}"
        )

        print()
        print(
            "Confusion matrix:"
        )

        print(
            matrix
        )

    # --------------------------------------------------------
    # Full dataset predictions
    # --------------------------------------------------------

    print()
    print(
        "Generating predictions for complete dataset..."
    )

    # IMPORTANT:
    # Generate predictions using the complete dataset,
    # not an undefined X_all variable.

    X_all = clean_features(
        df
    )

    all_scores = (
        -clf.decision_function(
            X_all
        )
    )

    all_prediction = (
        all_scores
        >= thresholds["warning"]
    ).astype(int)

    all_severity = np.where(
        all_scores >= thresholds["critical"],
        "CRITICAL",
        np.where(
            all_scores >= thresholds["warning"],
            "WARNING",
            "NORMAL",
        ),
    )

    results = df.copy()

    results["prediction"] = (
        all_prediction
    )

    results["anomaly_score"] = (
        all_scores
    )

    results["severity"] = (
        all_severity
    )

    prediction_file = (
        DATA_DIR
        / "network_metrics_with_predictions.csv"
    )

    results.to_csv(
        prediction_file,
        index=False,
    )

    print(
        f"Saved results to: "
        f"{prediction_file}"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print(
        "=" * 60
    )

    print(
        f"Model: {MODEL_FILE}"
    )

    print(
        f"Predictions: {prediction_file}"
    )

    print(
        f"Features: "
        f"{len(MODEL_FEATURE_COLS)}"
    )

    print(
        f"Training samples: "
        f"{len(X_train)}"
    )

    print(
        f"Total predictions: "
        f"{len(results)}"
    )

    print()
    print(
        "Severity distribution:"
    )

    print(
        results[
            "severity"
        ].value_counts()
    )

    print()
    print(
        "Prediction distribution:"
    )

    print(
        results[
            "prediction"
        ].value_counts()
    )

    print()
    print(
        "Thresholds:"
    )

    print(
        json.dumps(
            thresholds,
            indent=2,
        )
    )

    print(
        "=" * 60
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    train_model()