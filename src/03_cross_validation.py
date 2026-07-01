from pathlib import Path
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# Step 3 evaluates model stability using only the raw training split from Step 2.
# Preprocessing is fitted inside each fold. The final test set is not used here.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = RESULTS_DIR / "figures"

PROCESSED_DATA_PATH = RESULTS_DIR / "processed_data_clean.joblib"
CV_RESULTS_PATH = RESULTS_DIR / "cross_validation_results.csv"
REPORT_PATH = REPORTS_DIR / "03_cross_validation_report.md"
CV_F1_FIGURE_PATH = FIGURES_DIR / "cross_validation_f1_comparison.png"

RANDOM_STATE = 42
N_SPLITS = 5
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0


def dataframe_to_report_block(dataframe: pd.DataFrame, empty_message: str) -> str:
    """Format a dataframe for markdown without optional pandas dependencies."""
    if dataframe.empty:
        return empty_message
    return f"```text\n{dataframe.to_string(index=False)}\n```"


def calculate_scale_pos_weight(y_values: np.ndarray) -> tuple[float | None, int, int]:
    """Compute XGBoost positive-class weight from one fold's training labels."""
    normal_count = int(np.sum(y_values == NEGATIVE_LABEL))
    attack_count = int(np.sum(y_values == POSITIVE_LABEL))
    if attack_count == 0:
        return None, normal_count, attack_count
    return normal_count / attack_count, normal_count, attack_count


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Build a fresh preprocessor for one cross-validation fold."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_columns),
            ("categorical", categorical_transformer, categorical_columns),
        ],
        remainder="drop",
    )


def build_models(
    y_fold_train: np.ndarray,
) -> tuple[list[tuple[str, object]], list[dict[str, str]], float | None]:
    """Build fresh model objects for one fold with imbalance handling applied."""
    scale_pos_weight, normal_count, attack_count = calculate_scale_pos_weight(y_fold_train)
    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "KNN",
            KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        ),
    ]
    skipped_models = []

    try:
        from xgboost import XGBClassifier

        if scale_pos_weight is None:
            skipped_models.append(
                {
                    "model": "XGBoost",
                    "reason": "scale_pos_weight could not be computed because no attack samples were present in the fold training labels",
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
                        # Computed inside the fold from normal_count / attack_count.
                        scale_pos_weight=scale_pos_weight,
                    ),
                )
            )
    except ImportError as error:
        skipped_models.append(
            {
                "model": "XGBoost",
                "reason": f"xgboost is not installed: {error}",
            }
        )

    return models, skipped_models, scale_pos_weight


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Calculate binary metrics for one fold."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[NEGATIVE_LABEL, POSITIVE_LABEL],
    ).ravel()
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0),
        "false_positive_rate": false_positive_rate,
    }


def build_summary(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Create mean and standard-deviation metrics per model."""
    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "training_time_seconds",
        "prediction_time_seconds",
    ]
    summary = fold_results.groupby("model")[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{stat}_{metric}" for metric, stat in summary.columns]
    summary = summary.reset_index()

    ordered_columns = ["model"]
    for metric in metric_columns:
        ordered_columns.extend([f"mean_{metric}", f"std_{metric}"])
    return summary[ordered_columns].sort_values(
        by=["mean_f1_score", "mean_accuracy"],
        ascending=[False, False],
    )


def create_f1_figure(summary: pd.DataFrame) -> None:
    """Save a simple F1 comparison chart for cross-validation results."""
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(summary["model"], summary["mean_f1_score"], yerr=summary["std_f1_score"], capsize=4)
    axis.set_title("Cross-Validation F1-Score Comparison")
    axis.set_xlabel("Model")
    axis.set_ylabel("Mean F1-Score")
    axis.tick_params(axis="x", rotation=30)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(CV_F1_FIGURE_PATH, dpi=300)
    plt.close(figure)


def metric_pm_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Create a compact mean ± std table for the report."""
    table = pd.DataFrame({"model": summary["model"]})
    for metric in ["accuracy", "precision", "recall", "f1_score", "false_positive_rate"]:
        table[metric] = [
            f"{mean_value:.6f} ± {std_value:.6f}"
            for mean_value, std_value in zip(summary[f"mean_{metric}"], summary[f"std_{metric}"])
        ]
    return table


def build_interpretation(summary: pd.DataFrame) -> str:
    """Write a careful interpretation from the cross-validation summary."""
    best_model = summary.iloc[0]
    parts = [
        (
            f"{best_model['model']} had the highest mean F1-score "
            f"({best_model['mean_f1_score']:.6f} ± {best_model['std_f1_score']:.6f}) "
            "across the five folds."
        )
    ]

    if best_model["std_f1_score"] < 0.01:
        parts.append("The F1-score standard deviation is small, so performance was stable across folds.")
    else:
        parts.append("The F1-score standard deviation shows some fold-to-fold variation, so the test-set result should be read with that variability in mind.")

    random_forest = summary[summary["model"] == "Random Forest"]
    if not random_forest.empty and random_forest.iloc[0]["mean_f1_score"] >= summary["mean_f1_score"].max() - 0.01:
        parts.append("Random Forest remains among the strongest models, which supports its generalization beyond a single train/test split.")

    parts.append(
        "Cross-validation does not prove that overfitting is impossible, but it reduces the risk that high tree-based scores came from one lucky split."
    )
    return " ".join(parts)


def main() -> int:
    if not PROCESSED_DATA_PATH.exists():
        print(f"Error: processed data file not found at {PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}", file=sys.stderr)
        print("Run Step 2 first: python src/02_clean_preprocess.py", file=sys.stderr)
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading processed data: {PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}")
    processed_data = joblib.load(PROCESSED_DATA_PATH)
    required_keys = ["X_train_raw", "y_train", "numeric_columns", "categorical_columns"]
    missing_keys = [key for key in required_keys if key not in processed_data]
    if missing_keys:
        print(f"Error: processed data is missing required keys: {missing_keys}", file=sys.stderr)
        print("Run Step 2 again so raw cleaned train/test data is saved.", file=sys.stderr)
        return 1

    X_train_raw = processed_data["X_train_raw"]
    y_train = np.asarray(processed_data["y_train"])
    numeric_columns = processed_data["numeric_columns"]
    categorical_columns = processed_data["categorical_columns"]

    if not isinstance(X_train_raw, pd.DataFrame):
        print("Error: X_train_raw must be a pandas DataFrame. Run Step 2 again.", file=sys.stderr)
        return 1

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    fold_records = []
    skipped_records = []

    for fold_number, (train_index, validation_index) in enumerate(splitter.split(X_train_raw, y_train), start=1):
        print(f"\nFold {fold_number}/{N_SPLITS}")
        X_fold_train_raw = X_train_raw.iloc[train_index]
        X_fold_validation_raw = X_train_raw.iloc[validation_index]
        y_fold_train = y_train[train_index]
        y_fold_validation = y_train[validation_index]

        preprocessor = build_preprocessor(numeric_columns, categorical_columns)
        X_fold_train = preprocessor.fit_transform(X_fold_train_raw)
        X_fold_validation = preprocessor.transform(X_fold_validation_raw)

        models, skipped_models, scale_pos_weight = build_models(y_fold_train)
        for skipped in skipped_models:
            skipped_records.append({"fold": fold_number, **skipped})

        for model_name, model in models:
            print(f"Training {model_name}...")
            fit_start = time.perf_counter()
            model.fit(X_fold_train, y_fold_train)
            training_time = time.perf_counter() - fit_start

            predict_start = time.perf_counter()
            y_pred = model.predict(X_fold_validation)
            prediction_time = time.perf_counter() - predict_start

            metrics = calculate_metrics(y_fold_validation, y_pred)
            fold_records.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "training_time_seconds": round(training_time, 4),
                    "prediction_time_seconds": round(prediction_time, 4),
                    "accuracy": round(metrics["accuracy"], 6),
                    "precision": round(metrics["precision"], 6),
                    "recall": round(metrics["recall"], 6),
                    "f1_score": round(metrics["f1_score"], 6),
                    "false_positive_rate": round(metrics["false_positive_rate"], 6),
                    "xgboost_scale_pos_weight": round(scale_pos_weight, 6)
                    if model_name == "XGBoost" and scale_pos_weight is not None
                    else "",
                }
            )

    fold_results = pd.DataFrame(fold_records)
    if fold_results.empty:
        print("Error: no cross-validation results were produced.", file=sys.stderr)
        return 1

    summary = build_summary(fold_results)
    summary.to_csv(CV_RESULTS_PATH, index=False)
    create_f1_figure(summary)

    skipped_df = pd.DataFrame(skipped_records, columns=["fold", "model", "reason"])
    report_sections = [
        "# Step 3 Cross-Validation Report",
        "",
        "Cross-validation was added to check whether model performance is stable across different training folds, not just one train/test split.",
        "",
        "Stratified 5-Fold Cross-Validation was used with `shuffle=True` and `random_state=42`. Only `X_train_raw` and `y_train` from Step 2 were used. The final test set was not touched in this step.",
        "",
        "For each fold, preprocessing was fitted only on that fold's raw training data and then applied to the fold validation data.",
        "",
        "## Data Used",
        f"- X_train_raw shape: {X_train_raw.shape}",
        f"- y_train shape: {y_train.shape}",
        f"- Folds: {N_SPLITS}",
        "",
        "## Imbalance Handling",
        "Logistic Regression, Decision Tree, and Random Forest use `class_weight=\"balanced\"`. KNN uses `weights=\"distance\"` because it has no `class_weight` parameter. XGBoost computes `scale_pos_weight` inside each fold from that fold's training labels as normal_count / attack_count.",
        "",
        "## Cross-Validation Results",
        dataframe_to_report_block(metric_pm_table(summary), "No cross-validation summary available."),
        "",
        "## Skipped Models",
        dataframe_to_report_block(skipped_df, "No models were skipped."),
        "",
        "## Interpretation",
        build_interpretation(summary),
        "",
        "## Saved Outputs",
        f"- `{CV_RESULTS_PATH.relative_to(PROJECT_ROOT)}`",
        f"- `{CV_F1_FIGURE_PATH.relative_to(PROJECT_ROOT)}`",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report_sections), encoding="utf-8")

    print("\nCross-validation complete.")
    print(f"Saved results: {CV_RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved figure: {CV_F1_FIGURE_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
