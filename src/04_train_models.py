from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# Step 4 trains final traditional ML models on the full training set.
# It does not redo preprocessing and does not modify the original dataset.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = RESULTS_DIR / "models"
CONFUSION_MATRICES_DIR = RESULTS_DIR / "confusion_matrices"

PROCESSED_DATA_PATH = RESULTS_DIR / "processed_data_clean.joblib"
RESULTS_TABLE_PATH = RESULTS_DIR / "model_results.csv"
REPORT_PATH = REPORTS_DIR / "04_training_report.md"

RANDOM_STATE = 42
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0


def dataframe_to_report_block(dataframe: pd.DataFrame, empty_message: str) -> str:
    """Format a dataframe for markdown without optional pandas dependencies."""
    if dataframe.empty:
        return empty_message
    return f"```text\n{dataframe.to_string(index=False)}\n```"


def model_file_name(model_name: str) -> str:
    """Create stable filenames for saved model artifacts."""
    return model_name.lower().replace(" ", "_") + "_clean.joblib"


def build_class_distribution(y_values: np.ndarray, label: str) -> pd.DataFrame:
    """Return counts and percentages for binary class labels."""
    series = pd.Series(y_values, name="Attack_label")
    counts = series.value_counts().sort_index()
    distribution = counts.rename_axis("Attack_label").reset_index(name=f"{label}_count")
    distribution[f"{label}_percentage"] = (
        distribution[f"{label}_count"] / len(series) * 100
    ).round(4)
    return distribution


def calculate_scale_pos_weight(y_train: np.ndarray) -> tuple[float | None, int, int]:
    """Compute XGBoost positive-class weight from the training split only."""
    negative_count = int(np.sum(y_train == NEGATIVE_LABEL))
    positive_count = int(np.sum(y_train == POSITIVE_LABEL))
    if positive_count == 0:
        return None, negative_count, positive_count
    return negative_count / positive_count, negative_count, positive_count


def build_models(
    y_train: np.ndarray,
) -> tuple[list[tuple[str, object]], list[dict[str, str]], pd.DataFrame, float | None]:
    """Create model instances and record imbalance handling choices."""
    scale_pos_weight, negative_count, positive_count = calculate_scale_pos_weight(y_train)
    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                # Inverse-frequency class weights emphasize the minority normal class.
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(
                # Balanced class weights reduce bias toward the majority attack class.
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                # Each tree uses balanced class weights during fitting.
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "KNN",
            # KNN has no class_weight parameter; distance weighting gives closer
            # neighbors more influence during prediction.
            KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        ),
    ]
    skipped_models = []
    imbalance_records = [
        {
            "model": "Logistic Regression",
            "imbalance_handling": 'class_weight="balanced"',
        },
        {
            "model": "Decision Tree",
            "imbalance_handling": 'class_weight="balanced"',
        },
        {
            "model": "Random Forest",
            "imbalance_handling": 'class_weight="balanced"',
        },
        {
            "model": "KNN",
            "imbalance_handling": 'weights="distance"; KNN does not support class_weight',
        },
    ]

    try:
        from xgboost import XGBClassifier

        if scale_pos_weight is None:
            skipped_models.append(
                {
                    "model": "XGBoost",
                    "reason": "cannot compute scale_pos_weight because y_train has no positive samples",
                }
            )
        else:
            models.append(
                (
                    "XGBoost",
                    XGBClassifier(
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=0,
                        # Computed from y_train only: normal_count / attack_count.
                        scale_pos_weight=scale_pos_weight,
                    ),
                )
            )
            imbalance_records.append(
                {
                    "model": "XGBoost",
                    "imbalance_handling": (
                        f"scale_pos_weight={scale_pos_weight:.6f} "
                        f"({negative_count} normal / {positive_count} attack)"
                    ),
                }
            )
    except ImportError as error:
        skipped_models.append(
            {
                "model": "XGBoost",
                "reason": f"xgboost is not installed: {error}",
            }
        )

    return models, skipped_models, pd.DataFrame(imbalance_records), scale_pos_weight


def evaluate_model(y_test: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Calculate binary classification metrics and confusion matrix values."""
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[NEGATIVE_LABEL, POSITIVE_LABEL],
    ).ravel()
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        ),
        "false_positive_rate": false_positive_rate,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_confusion_matrix(model_name: str, metrics: dict[str, float | int]) -> Path:
    """Save a 2x2 confusion matrix CSV for a trained model."""
    matrix = pd.DataFrame(
        [
            [metrics["tn"], metrics["fp"]],
            [metrics["fn"], metrics["tp"]],
        ],
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )
    model_slug = model_file_name(model_name).replace("_clean.joblib", "")
    path = CONFUSION_MATRICES_DIR / f"confusion_matrix_{model_slug}.csv"
    matrix.to_csv(path)
    return path


def main() -> int:
    if not PROCESSED_DATA_PATH.exists():
        print(f"Error: processed data file not found at {PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}", file=sys.stderr)
        print("Run Step 2 first: python src/02_clean_preprocess.py", file=sys.stderr)
        return 1

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_MATRICES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading processed data: {PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}")
    processed_data = joblib.load(PROCESSED_DATA_PATH)

    required_keys = ["X_train", "X_test", "y_train", "y_test"]
    missing_keys = [key for key in required_keys if key not in processed_data]
    if missing_keys:
        print(f"Error: processed data is missing required keys: {missing_keys}", file=sys.stderr)
        return 1

    X_train = processed_data["X_train"]
    X_test = processed_data["X_test"]
    y_train = np.asarray(processed_data["y_train"])
    y_test = np.asarray(processed_data["y_test"])

    models, skipped_models, imbalance_handling_df, xgboost_scale_pos_weight = build_models(y_train)
    results = []
    trained_model_names = []

    for model_name, model in models:
        print(f"\nTraining {model_name}...")
        try:
            train_start = time.perf_counter()
            model.fit(X_train, y_train)
            training_time = time.perf_counter() - train_start

            predict_start = time.perf_counter()
            y_pred = model.predict(X_test)
            prediction_time = time.perf_counter() - predict_start

            metrics = evaluate_model(y_test, y_pred)
            model_path = MODELS_DIR / model_file_name(model_name)
            joblib.dump(model, model_path)
            confusion_matrix_path = save_confusion_matrix(model_name, metrics)

            result = {
                "model": model_name,
                "training_time_seconds": round(training_time, 4),
                "prediction_time_seconds": round(prediction_time, 4),
                "accuracy": round(metrics["accuracy"], 6),
                "precision": round(metrics["precision"], 6),
                "recall": round(metrics["recall"], 6),
                "f1_score": round(metrics["f1_score"], 6),
                "false_positive_rate": round(metrics["false_positive_rate"], 6),
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tp": metrics["tp"],
                "model_path": str(model_path.relative_to(PROJECT_ROOT)),
                "confusion_matrix_path": str(confusion_matrix_path.relative_to(PROJECT_ROOT)),
            }
            results.append(result)
            trained_model_names.append(model_name)

            print(
                f"{model_name}: F1={result['f1_score']}, "
                f"FPR={result['false_positive_rate']}, "
                f"train_time={result['training_time_seconds']}s"
            )
        except Exception as error:
            skipped_models.append(
                {
                    "model": model_name,
                    "reason": f"training or evaluation failed: {error}",
                }
            )
            print(f"Skipped {model_name}: {error}", file=sys.stderr)

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_TABLE_PATH, index=False)

    train_distribution = build_class_distribution(y_train, "train")
    test_distribution = build_class_distribution(y_test, "test")
    skipped_models_df = pd.DataFrame(skipped_models, columns=["model", "reason"])

    if results_df.empty:
        best_f1_text = "No models were trained successfully."
        best_fpr_text = "No models were trained successfully."
        interpretation = (
            "No model results are available. Check the skipped model reasons and rerun the script."
        )
    else:
        best_f1 = results_df.sort_values(
            by=["f1_score", "accuracy"],
            ascending=[False, False],
        ).iloc[0]
        best_fpr = results_df.sort_values(
            by=["false_positive_rate", "f1_score"],
            ascending=[True, False],
        ).iloc[0]
        best_f1_text = (
            f"{best_f1['model']} with F1-score {best_f1['f1_score']:.6f}"
        )
        best_fpr_text = (
            f"{best_fpr['model']} with false positive rate {best_fpr['false_positive_rate']:.6f}"
        )
        interpretation = (
            f"{best_f1['model']} produced the strongest F1-score on the cleaned test set. "
            f"{best_fpr['model']} produced the lowest false positive rate, which is useful "
            "when reducing normal traffic incorrectly flagged as attacks is important. "
            "Balanced class weights give more importance to the minority class during training, "
            "while KNN uses distance weighting because it does not directly support class_weight. "
            "These baseline results should be compared before any later tuning or threshold work."
        )

    metrics_columns = [
        "model",
        "training_time_seconds",
        "prediction_time_seconds",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    report_sections = [
        "# Step 4 Final Training Report",
        "",
        "These final models were trained once on the full training set from Step 2. "
        "This script does not redo preprocessing, does not modify the original dataset, "
        "does not use the test set for fitting, and does not perform hyperparameter tuning.",
        "",
        "## Processed Data",
        f"- Source: `{PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}`",
        f"- Target: `{processed_data.get('target_column', 'Attack_label')}`",
        "",
        "## Train/Test Shapes",
        f"- X_train shape: {X_train.shape}",
        f"- X_test shape: {X_test.shape}",
        f"- y_train shape: {y_train.shape}",
        f"- y_test shape: {y_test.shape}",
        "",
        "## Class Distribution In Train",
        dataframe_to_report_block(train_distribution, "No train class distribution available."),
        "",
        "## Class Distribution In Test",
        dataframe_to_report_block(test_distribution, "No test class distribution available."),
        "",
        "## Imbalance Handling",
        "Balanced class weights give more importance to the minority class during training by "
        "assigning class weights inversely proportional to class frequency. In this dataset, "
        "normal traffic is the minority class and attack traffic is the majority class.",
        "",
        dataframe_to_report_block(
            imbalance_handling_df,
            "No imbalance handling information available.",
        ),
        "",
        "## XGBoost scale_pos_weight",
        (
            f"`{xgboost_scale_pos_weight:.6f}` computed from `y_train` as "
            "`negative_count / positive_count`, where negative class 0 is normal traffic "
            "and positive class 1 is attack traffic."
            if xgboost_scale_pos_weight is not None
            else "Not available because XGBoost was skipped or the value could not be computed."
        ),
        "",
        "KNN uses `weights=\"distance\"` because it does not directly support `class_weight`.",
        "",
        "## Models Trained",
        dataframe_to_report_block(
            pd.DataFrame({"model": trained_model_names}),
            "No models were trained successfully.",
        ),
        "",
        "## Skipped Models",
        dataframe_to_report_block(skipped_models_df, "No models were skipped."),
        "",
        "## Metrics",
        dataframe_to_report_block(
            results_df[metrics_columns] if not results_df.empty else results_df,
            "No metrics available.",
        ),
        "",
        "## Best Model By F1-Score",
        best_f1_text,
        "",
        "## Best Model By Lowest False Positive Rate",
        best_fpr_text,
        "",
        "## Short Interpretation",
        interpretation,
        "",
        "## Saved Outputs",
        f"- `{RESULTS_TABLE_PATH.relative_to(PROJECT_ROOT)}`",
        f"- Trained models: `{MODELS_DIR.relative_to(PROJECT_ROOT)}/`",
        f"- Confusion matrices: `{CONFUSION_MATRICES_DIR.relative_to(PROJECT_ROOT)}/`",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report_sections), encoding="utf-8")

    print("\nTraining complete.")
    print(f"Models trained: {', '.join(trained_model_names) if trained_model_names else 'none'}")
    if skipped_models:
        print("Skipped models:")
        for skipped in skipped_models:
            print(f"- {skipped['model']}: {skipped['reason']}")
    print(f"Saved results: {RESULTS_TABLE_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")

    return 0 if trained_model_names else 1


if __name__ == "__main__":
    raise SystemExit(main())
