
from pathlib import Path
import json

import joblib
import mlflow
import pandas as pd

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import StudentFeatureEngineer


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "data.csv"
MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "dropout_model.joblib"
METRICS_PATH = MODEL_DIR / "test_metrics.json"

# Reproducibility settings
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_data():
    """Load the dataset and separate features from the target."""

    df = pd.read_csv(DATA_PATH, sep=";")

    # Clean dataset column names.
    df.columns = (
        df.columns
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    if "Target" not in df.columns:
        raise ValueError("Target column not found.")

    # Keep the three original student outcome categories.
    df = df[
        df["Target"].isin(["Dropout", "Graduate", "Enrolled"])
    ].copy()

    # Binary target:
    # 1 = Dropout
    # 0 = Graduate or Enrolled
    y = (df["Target"] == "Dropout").astype(int)

    X = df.drop(columns=["Target"])

    return X, y


def build_pipeline(model, scale_numeric=False):
    """Build one complete feature engineering and ML pipeline."""

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(
                    dtype_include=["int64", "float64", "int32", "float32"]
                ),
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(
                    dtype_exclude=["int64", "float64", "int32", "float32"]
                ),
            ),
        ],
        remainder="drop",
    )

    # All preprocessing is included in one pipeline.
    return Pipeline([
        ("feature_engineering", StudentFeatureEngineer()),
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset.
    X, y = load_data()

    # 2. Split into training and testing data.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 3. Prepare cross-validation.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # 4. Define candidate models.
    candidates = {
        "logistic_regression": build_pipeline(
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            scale_numeric=True,
        ),

        "random_forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
    }

    # 5. Configure MLflow experiment tracking.
    mlflow.set_tracking_uri(
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    )

    mlflow.set_experiment("student-dropout-early-warning")

    best_name = None
    best_pipeline = None
    best_cv_score = -1.0

    print("\nSTUDENT DROPOUT MODEL TRAINING")
    print("--------------------------------")

    print(f"Total records: {len(X)}")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Dropout cases: {int(y.sum())}")

    print("\nComparing models using 5-fold cross-validation...")

    # 6. Compare candidate models.
    for name, pipeline in candidates.items():

        with mlflow.start_run(run_name=name):

            scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="average_precision",
                n_jobs=-1,
            )

            mean_score = float(
                scores["test_score"].mean()
            )

            std_score = float(
                scores["test_score"].std()
            )

            mlflow.log_param("model_name", name)
            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("cv_folds", 5)

            mlflow.log_metric(
                "cv_average_precision_mean",
                mean_score,
            )

            mlflow.log_metric(
                "cv_average_precision_std",
                std_score,
            )

            print(
                f"{name}: {mean_score:.4f} "
                f"(+/- {std_score:.4f})"
            )

            # Select the model with the highest average precision.
            if mean_score > best_cv_score:

                best_name = name
                best_pipeline = pipeline
                best_cv_score = mean_score

    print(f"\nSelected model: {best_name}")

    # 7. Train the selected model on the full training split.
    print("Training selected model...")

    best_pipeline.fit(X_train, y_train)

    # 8. Predict on previously unseen test data.
    probabilities = best_pipeline.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # 9. Calculate evaluation metrics.
    metrics = {
        "selected_model": best_name,

        "cv_average_precision_mean": best_cv_score,

        "test_accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "test_precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        "test_recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        "test_f1": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        "test_average_precision": float(
            average_precision_score(
                y_test,
                probabilities,
            )
        ),

        "test_roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities,
            )
        ),

        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["Not dropout", "Dropout"],
            output_dict=True,
            zero_division=0,
        ),

        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
        ).tolist(),
    }

    # 10. Save the trained pipeline.
    joblib.dump(best_pipeline, MODEL_PATH)

    # 11. Save evaluation results.
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nMODEL EVALUATION RESULTS")
    print("------------------------")

    for name, value in metrics.items():

        if name not in [
            "classification_report",
            "confusion_matrix",
        ]:
            print(f"{name}: {value}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Not dropout", "Dropout"],
            zero_division=0,
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
