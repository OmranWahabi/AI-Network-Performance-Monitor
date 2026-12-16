"""
src/model.py

Train an Isolation Forest anomaly detector using the canonical
network features defined in src/features.py.

The model:
- Loads the synthetic network metrics dataset.
- Uses the canonical feature list.
- Handles missing values using training medians.
- Trains an IsolationForest.
- Evaluates predictions against the synthetic is_anomaly label.
- Saves the trained model, feature medians, configuration,
  and predictions.

This project is intended for portfolio/educational use.
Do NOT use with confidential or real customer data without
appropriate security and privacy controls.
"""

from pathlib import Path
import sys
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# IMPORT CANONICAL FEATURES
# ============================================================

from src.features import FEATURE_COLS as CANONICAL_FEATURES


FEATURE_COLS = CANONICAL_FEATURES


# ============================================================
# PATHS
# ============================================================

DATA_PATH = ROOT / "data" / "network_metrics.csv"

OUTPUT_PATH = (
    ROOT / "data" / "network_metrics_with_predictions.csv"
)

MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "isolation_forest.joblib"

FEATURE_MEDIANS_PATH = (
    MODEL_DIR / "feature_medians.csv"
)

MODEL_CONFIG_PATH = (
    MODEL_DIR / "model_config.json"
)


# ============================================================
# DATA LOADING
# ============================================================

def load_data(path=DATA_PATH):
    """
    Load the network metrics CSV.
    """

    path = Path(path)

    if not path.exists():
        return None

    return pd.read_csv(
        path,
        parse_dates=["timestamp"],
    )


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(df, medians=None):
    """
    Prepare the canonical feature matrix.

    Missing values are replaced with medians.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset.

    medians : dict or None
        Optional precomputed feature medians.

    Returns
    -------
    pandas.DataFrame
        Feature matrix.
    """

    missing = [
        column
        for column in FEATURE_COLS
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required features: {missing}"
        )

    X = df[FEATURE_COLS].copy()

    # Make sure numerical features are actually numeric.
    for column in FEATURE_COLS:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    if medians is None:
        medians = X.median().to_dict()

    X = X.fillna(medians)

    return X


# ============================================================
# TRAIN + PREDICT
# ============================================================

def train_and_predict(
    df,
    contamination=0.05,
    random_state=42,
):
    """
    Train IsolationForest and generate predictions.
    """

    X = preprocess(df)

    clf = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )

    clf.fit(X)

    # Lower decision_function values indicate more anomalous
    # observations.
    decision_scores = clf.decision_function(X)

    # Convert to intuitive score:
    # higher = more anomalous
    anomaly_score = -decision_scores

    # IsolationForest:
    #  1  = normal
    # -1  = anomaly
    preds = clf.predict(X)

    predicted_anomaly = (
        preds == -1
    ).astype(int)

    result_df = df.copy()

    result_df["anomaly_score"] = anomaly_score

    result_df["prediction"] = predicted_anomaly

    return result_df, clf


# ============================================================
# EVALUATION
# ============================================================

def evaluate_if_ground_truth(df_with_preds):
    """
    Evaluate predictions if the synthetic ground-truth
    column 'is_anomaly' exists.
    """

    if "is_anomaly" not in df_with_preds.columns:
        return None

    y_true = (
        df_with_preds["is_anomaly"]
        .astype(int)
    )

    y_pred = (
        df_with_preds["prediction"]
        .astype(int)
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

    cm = confusion_matrix(
        y_true,
        y_pred,
    )

    if cm.shape == (2, 2):

        tn, fp, fn, tp = cm.ravel()

        fpr = (
            fp / (fp + tn)
            if (fp + tn) > 0
            else 0.0
        )

    else:
        fpr = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "fpr": fpr,
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    df,
    path=OUTPUT_PATH,
):
    """
    Save predictions to CSV.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        path,
        index=False,
    )

    print(
        f"Saved results to: {path.resolve()}"
    )


# ============================================================
# SAVE MODEL
# ============================================================

def save_model(
    clf,
    path=MODEL_PATH,
):
    """
    Save trained IsolationForest.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        clf,
        path,
    )

    print(
        f"Saved model to: {path.resolve()}"
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(
    path=MODEL_PATH,
):
    """
    Load previously trained model.
    """

    path = Path(path)

    if not path.exists():
        return None

    return joblib.load(path)


# ============================================================
# SAVE FEATURE MEDIANS
# ============================================================

def save_feature_medians(
    medians: dict,
    path=FEATURE_MEDIANS_PATH,
):
    """
    Save feature medians used during training.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        [medians]
    ).to_csv(
        path,
        index=False,
    )

    print(
        f"Saved feature medians to: {path.resolve()}"
    )


# ============================================================
# LOAD FEATURE MEDIANS
# ============================================================

def load_feature_medians(
    path=DATA_PATH,
):
    """
    Load feature medians.

    If a previously saved medians file exists,
    use it. Otherwise calculate medians from
    the training dataset.
    """

    if FEATURE_MEDIANS_PATH.exists():

        df_medians = pd.read_csv(
            FEATURE_MEDIANS_PATH
        )

        medians = (
            df_medians
            .iloc[0]
            .to_dict()
        )

        return {
            feature: float(
                medians.get(feature, 0.0)
            )
            for feature in FEATURE_COLS
        }

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Training data not found: {path}"
        )

    df = pd.read_csv(path)

    medians = (
        df[FEATURE_COLS]
        .median()
        .to_dict()
    )

    return medians


# ============================================================
# VALIDATE MODEL FEATURES
# ============================================================

def validate_model_features(clf):
    """
    Verify that the trained model uses the canonical
    feature order.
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
        FEATURE_COLS
    )

    return (
        model_features
        == expected_features,
        model_features,
    )


# ============================================================
# BACKUP EXISTING FILE
# ============================================================

def backup_if_exists(
    path: Path,
):
    """
    Backup an existing model artifact.
    """

    path = Path(path)

    if not path.exists():
        return

    timestamp = datetime.utcnow().strftime(
        "%Y%m%d_%H%M%S"
    )

    destination = path.with_name(
        f"{path.stem}_backup_{timestamp}{path.suffix}"
    )

    try:

        path.replace(destination)

        print(
            f"Backed up {path} -> {destination}"
        )

    except Exception as error:

        print(
            f"Could not backup {path}: {error}"
        )


# ============================================================
# MODEL CONFIG
# ============================================================

def save_model_config(
    config: dict,
    path=MODEL_CONFIG_PATH,
):
    """
    Save model configuration as JSON.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=2,
            default=str,
        )

    print(
        f"Saved model config to: {path.resolve()}"
    )


def load_model_config(
    path=MODEL_CONFIG_PATH,
):
    """
    Load model configuration.
    """

    path = Path(path)

    if not path.exists():
        return None

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# ============================================================
# REAL-TIME PREDICTION
# ============================================================

def predict_from_features(
    features: dict,
    clf=None,
    medians: dict = None,
):
    """
    Predict anomaly from a dictionary of real-time features.

    Returns
    -------
    predicted_anomaly : int or None
        1 = anomaly
        0 = normal

    anomaly_score : float or None
        Higher values indicate greater anomaly.
    """

    if clf is None:
        clf = load_model()

    if clf is None:
        return None, None

    # Validate schema.
    valid, model_features = (
        validate_model_features(clf)
    )

    if not valid:

        raise ValueError(
            "Model feature schema mismatch.\n"
            f"Model: {model_features}\n"
            f"Expected: {FEATURE_COLS}"
        )

    if medians is None:

        try:

            medians = load_feature_medians()

        except Exception:

            medians = {
                feature: 0.0
                for feature in FEATURE_COLS
            }

    values = []

    for feature in FEATURE_COLS:

        value = features.get(
            feature,
            medians.get(
                feature,
                np.nan,
            ),
        )

        if value is None:
            value = medians.get(
                feature,
                0.0,
            )

        try:
            value = float(value)

        except (
            TypeError,
            ValueError,
        ):
            value = medians.get(
                feature,
                0.0,
            )

        if np.isnan(value):

            value = medians.get(
                feature,
                0.0,
            )

        values.append(value)

    X = pd.DataFrame(
        [values],
        columns=FEATURE_COLS,
    )

    X = X.fillna(medians)

    prediction = clf.predict(X)

    score = clf.decision_function(X)

    predicted_anomaly = int(
        prediction[0] == -1
    )

    anomaly_score = float(
        -score[0]
    )

    return (
        predicted_anomaly,
        anomaly_score,
    )


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def run(
    input_path=DATA_PATH,
    contamination=0.05,
):
    """
    Complete model training pipeline.
    """

    print("=" * 60)
    print("NETWORK ANOMALY DETECTOR")
    print("=" * 60)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_data(input_path)

    if df is None:
        raise FileNotFoundError(
            f"Input dataset not found at:\n"
            f"{input_path}\n\n"
            "Run first:\n"
            "python src/generate_data.py"
        )

    df = df.sort_values("timestamp").reset_index(drop=True)

    print(f"Dataset loaded: {len(df)} rows")

    # --------------------------------------------------------
    # Validate features
    # --------------------------------------------------------

    missing = [
        column
        for column in FEATURE_COLS
        if column not in df.columns
    ]

    if missing:

        raise KeyError(
            "Dataset is missing required "
            f"features: {missing}"
        )

    print(
        "Canonical features:"
    )

    for feature in FEATURE_COLS:
        print(
            f"  - {feature}"
        )

    # --------------------------------------------------------
    # Train / test split
    # --------------------------------------------------------

    if "is_anomaly" in df.columns:

        train_df, test_df = train_test_split(
            df,
            test_size=0.20,
            random_state=42,
            stratify=df["is_anomaly"],
        )

    else:

        train_df = df
        test_df = None

    print(
        f"\nTraining rows: {len(train_df)}"
    )

    if test_df is not None:

        print(
            f"Testing rows:  {len(test_df)}"
        )

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    print(
        "\nTraining IsolationForest..."
    )

    results_train, clf = train_and_predict(
        train_df,
        contamination=contamination,
    )

    # --------------------------------------------------------
    # Validate trained model
    # --------------------------------------------------------

    valid, model_features = (
        validate_model_features(clf)
    )

    if not valid:

        raise ValueError(
            "Trained model feature schema "
            "does not match canonical features."
        )

    print(
        "\nModel feature schema validated."
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    save_model(clf)

    # --------------------------------------------------------
    # Save medians
    # --------------------------------------------------------

    medians = (
        train_df[FEATURE_COLS]
        .median()
        .to_dict()
    )

    save_feature_medians(
        medians
    )

    # --------------------------------------------------------
    # Model thresholds
    # --------------------------------------------------------

    print(
        "\nCalculating anomaly thresholds..."
    )

    X_train = preprocess(
        train_df,
        medians=medians,
    )

    train_scores = (
        -clf.decision_function(X_train)
    )

    if "is_anomaly" in train_df.columns:

        normal_mask = (
            train_df["is_anomaly"]
            .values
            == 0
        )

        normal_scores = (
            train_scores[normal_mask]
        )

    else:

        normal_scores = train_scores

    p75 = float(
        np.percentile(
            normal_scores,
            75,
        )
    )

    p95 = float(
        np.percentile(
            normal_scores,
            95,
        )
    )

    p99 = float(
        np.percentile(
            normal_scores,
            99,
        )
    )

    thresholds = {
        "normal": p75,
        "warning": p95,
        "critical": p99,
    }

    config = {
        "feature_cols": FEATURE_COLS,
        "contamination": contamination,
        "thresholds": thresholds,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "training_samples": int(
            len(train_df)
        ),
    }

    save_model_config(config)

    # --------------------------------------------------------
    # Evaluate on test data
    # --------------------------------------------------------

    eval_res = None

    if test_df is not None:

        X_test = preprocess(
            test_df,
            medians=medians,
        )

        predictions = clf.predict(
            X_test
        )

        predicted = (
            predictions == -1
        ).astype(int)

        test_results = test_df.copy()

        test_results[
            "prediction"
        ] = predicted

        test_results[
            "anomaly_score"
        ] = -clf.decision_function(
            X_test
        )

        eval_res = (
            evaluate_if_ground_truth(
                test_results
            )
        )

        if eval_res is not None:

            print(
                "\nEvaluation on held-out "
                "test partition:"
            )

            print(
                f" Precision: "
                f"{eval_res['precision']:.3f}"
            )

            print(
                f" Recall:    "
                f"{eval_res['recall']:.3f}"
            )

            print(
                f" F1-score:  "
                f"{eval_res['f1']:.3f}"
            )

            print(
                f" FPR:       "
                f"{eval_res['fpr']:.3f}"
            )

            print(
                "\nConfusion matrix:"
            )

            print(
                eval_res[
                    "confusion_matrix"
                ]
            )

    else:

        test_results = None

    # --------------------------------------------------------
    # Save full predictions
    # --------------------------------------------------------

    save_results(
        results_train
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 60
    )

    print(
        "TRAINING COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 60
    )

    print(
        f"Model: {MODEL_PATH}"
    )

    print(
        f"Predictions: {OUTPUT_PATH}"
    )

    print(
        f"Features: {len(FEATURE_COLS)}"
    )

    print(
        f"Training samples: {len(train_df)}"
    )

    if test_df is not None:

        print(
            f"Test samples: {len(test_df)}"
        )

    return {
        "model": clf,
        "train_results": results_train,
        "test_results": test_results,
        "eval": eval_res,
    }


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run()