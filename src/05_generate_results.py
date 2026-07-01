from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# Step 5 generates final result tables and figures from Step 4 outputs.
# It does not retrain models, redo preprocessing, or modify the original dataset.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_RESULTS_PATH = RESULTS_DIR / "model_results.csv"
CV_RESULTS_PATH = RESULTS_DIR / "cross_validation_results.csv"
FINAL_COMPARISON_PATH = RESULTS_DIR / "final_model_comparison.csv"
REPORT_PATH = REPORTS_DIR / "05_results_summary_report.md"

FIGURE_PATHS = {
    "accuracy": FIGURES_DIR / "accuracy_comparison.png",
    "f1_score": FIGURES_DIR / "f1_score_comparison.png",
    "false_positive_rate": FIGURES_DIR / "false_positive_rate_comparison.png",
    "prediction_time_seconds": FIGURES_DIR / "prediction_time_comparison.png",
}

REQUIRED_COLUMNS = [
    "model",
    "prediction_time_seconds",
    "accuracy",
    "recall",
    "f1_score",
    "false_positive_rate",
]


def dataframe_to_report_block(dataframe: pd.DataFrame, empty_message: str) -> str:
    """Format a dataframe for markdown without optional pandas dependencies."""
    if dataframe.empty:
        return empty_message
    return f"```text\n{dataframe.to_string(index=False)}\n```"


def create_bar_chart(
    results: pd.DataFrame,
    metric_column: str,
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    """Save a simple matplotlib bar chart using default styling."""
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(results["model"], results[metric_column])
    axis.set_title(title)
    axis.set_xlabel("Model")
    axis.set_ylabel(y_label)
    axis.tick_params(axis="x", rotation=30)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def best_model_text(row: pd.Series, metric_name: str, lower_is_better: bool = False) -> str:
    """Create a concise best-model line for the report."""
    direction = "lowest" if lower_is_better else "highest"
    return f"{row['model']} with the {direction} {metric_name} of {row[metric_name]:.6f}"


def model_row(results: pd.DataFrame, model_name: str) -> pd.Series | None:
    """Return one model row by name when it exists in the results table."""
    matches = results[results["model"] == model_name]
    if matches.empty:
        return None
    return matches.iloc[0]


def build_cv_summary() -> str:
    """Summarize cross-validation results if Step 3 output is available."""
    if not CV_RESULTS_PATH.exists():
        return "Cross-validation results were not found. Run `python src/03_cross_validation.py` before Step 5 to include them."

    cv_results = pd.read_csv(CV_RESULTS_PATH)
    required_columns = {"model", "mean_f1_score", "std_f1_score"}
    if not required_columns.issubset(cv_results.columns):
        return "Cross-validation results were found, but the expected summary columns were missing."

    best_cv = cv_results.sort_values(
        by=["mean_f1_score"],
        ascending=False,
    ).iloc[0]
    return (
        f"In Stratified 5-Fold Cross-Validation on the training set, {best_cv['model']} "
        f"had the highest mean F1-score ({best_cv['mean_f1_score']:.6f} ± "
        f"{best_cv['std_f1_score']:.6f}). Preprocessing was fitted inside each fold. "
        "The final comparison below still uses the untouched test set."
    )


def main() -> int:
    if not MODEL_RESULTS_PATH.exists():
        print(
            f"Error: model results file not found at {MODEL_RESULTS_PATH.relative_to(PROJECT_ROOT)}",
            file=sys.stderr,
        )
        print("Run Step 4 first: python src/04_train_models.py", file=sys.stderr)
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading model results: {MODEL_RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    results = pd.read_csv(MODEL_RESULTS_PATH)

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in results.columns]
    if missing_columns:
        print(f"Error: model results file is missing columns: {missing_columns}", file=sys.stderr)
        return 1

    final_results = results.sort_values(
        by=["f1_score", "accuracy"],
        ascending=[False, False],
    ).reset_index(drop=True)
    final_results.to_csv(FINAL_COMPARISON_PATH, index=False)

    create_bar_chart(
        final_results,
        "accuracy",
        "Accuracy Comparison",
        "Accuracy",
        FIGURE_PATHS["accuracy"],
    )
    create_bar_chart(
        final_results,
        "f1_score",
        "F1-Score Comparison",
        "F1-Score",
        FIGURE_PATHS["f1_score"],
    )
    create_bar_chart(
        final_results,
        "false_positive_rate",
        "False Positive Rate Comparison",
        "False Positive Rate",
        FIGURE_PATHS["false_positive_rate"],
    )
    create_bar_chart(
        final_results,
        "prediction_time_seconds",
        "Prediction Time Comparison",
        "Prediction Time (seconds)",
        FIGURE_PATHS["prediction_time_seconds"],
    )

    best_f1 = final_results.sort_values(
        by=["f1_score", "accuracy"],
        ascending=[False, False],
    ).iloc[0]
    best_accuracy = final_results.sort_values(
        by=["accuracy", "f1_score"],
        ascending=[False, False],
    ).iloc[0]
    best_recall = final_results.sort_values(
        by=["recall", "f1_score"],
        ascending=[False, False],
    ).iloc[0]
    best_fpr = final_results.sort_values(
        by=["false_positive_rate", "f1_score"],
        ascending=[True, False],
    ).iloc[0]

    comparison_columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "prediction_time_seconds",
    ]
    available_comparison_columns = [
        column for column in comparison_columns if column in final_results.columns
    ]

    logistic_regression = model_row(final_results, "Logistic Regression")
    knn = model_row(final_results, "KNN")
    xgboost = model_row(final_results, "XGBoost")
    cv_summary = build_cv_summary()

    interpretation_parts = [
        f"Using the final cleaned feature set, {best_f1['model']} provides the strongest "
        f"overall F1-score ({best_f1['f1_score']:.6f}), indicating the best balance between "
        "precision and recall among the evaluated models.",
        f"{best_accuracy['model']} also achieves the highest accuracy "
        f"({best_accuracy['accuracy']:.6f}), while {best_recall['model']} achieves the highest "
        f"recall ({best_recall['recall']:.6f}).",
        f"{best_fpr['model']} provides the lowest false positive rate "
        f"({best_fpr['false_positive_rate']:.6f}), which is important for reducing benign "
        "IoT traffic incorrectly flagged as anomalous.",
    ]
    if xgboost is not None and best_fpr["model"] == "XGBoost":
        interpretation_parts.append(
            "After explicit imbalance handling in Step 4, XGBoost provides the lowest false "
            "positive rate among the evaluated models."
        )
    if logistic_regression is not None:
        interpretation_parts.append(
            "Logistic Regression still has a low false positive rate "
            f"({logistic_regression['false_positive_rate']:.6f}), but its recall "
            f"({logistic_regression['recall']:.6f}) is much lower than the strongest models, "
            "so it is not the best security choice when missed attacks are costly."
        )
    if knn is not None:
        interpretation_parts.append(
            f"KNN remains weaker because it has a high false positive rate "
            f"({knn['false_positive_rate']:.6f}) and the slowest prediction time "
            f"({knn['prediction_time_seconds']:.4f} seconds) in this comparison."
        )
    interpretation = " ".join(interpretation_parts)

    report_sections = [
        "# Step 5 Results Summary Report",
        "",
        "These results are based on the final cleaned feature set from Step 2 and the final "
        "model training outputs from Step 4. This script does not retrain models, redo "
        "preprocessing, or modify the original dataset.",
        "",
        "## Cross-Validation Context",
        cv_summary,
        "",
        "## Final Model Comparison",
        dataframe_to_report_block(
            final_results[available_comparison_columns],
            "No model comparison results available.",
        ),
        "",
        "## Best Model By F1-Score",
        best_model_text(best_f1, "f1_score"),
        "",
        "## Best Model By Accuracy",
        best_model_text(best_accuracy, "accuracy"),
        "",
        "## Best Model By Recall",
        best_model_text(best_recall, "recall"),
        "",
        "## Best Model By Lowest False Positive Rate",
        best_model_text(best_fpr, "false_positive_rate", lower_is_better=True),
        "",
        "## Interpretation For Paper Results Section",
        interpretation,
        "",
        "## Saved Outputs",
        f"- `{FINAL_COMPARISON_PATH.relative_to(PROJECT_ROOT)}`",
        f"- `{FIGURE_PATHS['accuracy'].relative_to(PROJECT_ROOT)}`",
        f"- `{FIGURE_PATHS['f1_score'].relative_to(PROJECT_ROOT)}`",
        f"- `{FIGURE_PATHS['false_positive_rate'].relative_to(PROJECT_ROOT)}`",
        f"- `{FIGURE_PATHS['prediction_time_seconds'].relative_to(PROJECT_ROOT)}`",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report_sections), encoding="utf-8")

    print("\nResult generation complete.")
    print(f"Saved final comparison: {FINAL_COMPARISON_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print("Saved figures:")
    for path in FIGURE_PATHS.values():
        print(f"- {path.relative_to(PROJECT_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
