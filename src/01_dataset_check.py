from pathlib import Path
import sys

import pandas as pd


# Step 1 only inspects the dataset. It does not modify, preprocess, or train.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_RELATIVE_PATH = Path("data") / "ML-EdgeIIoT-dataset.csv"
DATASET_PATH = PROJECT_ROOT / DATASET_RELATIVE_PATH

REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_PATH = REPORTS_DIR / "01_dataset_check_report.md"
COLUMNS_PATH = RESULTS_DIR / "dataset_columns.csv"
LABEL_DISTRIBUTION_PATH = RESULTS_DIR / "label_distribution.csv"
ATTACK_TYPE_DISTRIBUTION_PATH = RESULTS_DIR / "attack_type_distribution.csv"


def build_distribution_table(series: pd.Series, column_name: str) -> pd.DataFrame:
    """Return counts and percentages for a target or category column."""
    counts = series.value_counts(dropna=False)
    distribution = counts.rename_axis(column_name).reset_index(name="count")
    distribution["percentage"] = (distribution["count"] / len(series) * 100).round(4)
    return distribution


def dataframe_to_markdown(dataframe: pd.DataFrame, empty_message: str) -> str:
    """Convert a dataframe to a report block without optional dependencies."""
    if dataframe.empty:
        return empty_message
    return f"```text\n{dataframe.to_string(index=False)}\n```"


def main() -> int:
    if not DATASET_PATH.exists():
        print(f"Error: dataset file not found at {DATASET_RELATIVE_PATH}", file=sys.stderr)
        print("Run this script from the project after placing the dataset in data/.", file=sys.stderr)
        return 1

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {DATASET_RELATIVE_PATH}")
    df = pd.read_csv(DATASET_PATH, low_memory=False)

    dataset_shape = df.shape
    duplicate_count = int(df.duplicated().sum())
    missing_summary = (
        df.isna()
        .sum()
        .reset_index()
        .rename(columns={"index": "column_name", 0: "missing_count"})
    )
    missing_summary["missing_percentage"] = (
        missing_summary["missing_count"] / len(df) * 100
    ).round(4)
    missing_summary_nonzero = missing_summary[missing_summary["missing_count"] > 0]

    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

    column_summary = pd.DataFrame(
        {
            "position": range(1, len(df.columns) + 1),
            "column_name": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
            "column_group": [
                "numeric"
                if column in numeric_columns
                else "categorical/object"
                if column in categorical_columns
                else "other"
                for column in df.columns
            ],
        }
    )
    column_summary.to_csv(COLUMNS_PATH, index=False)

    label_distribution = None
    if "Attack_label" in df.columns:
        label_distribution = build_distribution_table(df["Attack_label"], "Attack_label")
        label_distribution.to_csv(LABEL_DISTRIBUTION_PATH, index=False)

    attack_type_distribution = None
    if "Attack_type" in df.columns:
        attack_type_distribution = build_distribution_table(df["Attack_type"], "Attack_type")
        attack_type_distribution.to_csv(ATTACK_TYPE_DISTRIBUTION_PATH, index=False)

    print("\nDataset shape:")
    print(dataset_shape)

    print("\nColumn names:")
    for column in df.columns:
        print(column)

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(missing_summary.to_string(index=False))

    print("\nDuplicated rows:")
    print(duplicate_count)

    if label_distribution is not None:
        print("\nAttack_label distribution:")
        print(label_distribution.to_string(index=False))
    else:
        print("\nAttack_label column not found.")

    if attack_type_distribution is not None:
        print("\nAttack_type distribution:")
        print(attack_type_distribution.to_string(index=False))
    else:
        print("\nAttack_type column not found.")

    print("\nColumn type counts:")
    print(f"Numeric columns: {len(numeric_columns)}")
    print(f"Categorical/object columns: {len(categorical_columns)}")

    report_sections = [
        "# Step 1 Dataset Check Report",
        "",
        "This step only checks the dataset structure and basic quality indicators. "
        "It does not modify the original dataset, preprocess data, or train any model.",
        "",
        "## Dataset Path",
        f"`{DATASET_RELATIVE_PATH}`",
        "",
        "## Dataset Shape",
        f"- Rows: {dataset_shape[0]}",
        f"- Columns: {dataset_shape[1]}",
        "",
        "## Duplicate Count",
        f"- Duplicated rows: {duplicate_count}",
        "",
        "## Missing Value Summary",
        dataframe_to_markdown(
            missing_summary_nonzero,
            "No missing values found.",
        ),
        "",
        "## Numeric/Categorical Column Counts",
        f"- Numeric columns: {len(numeric_columns)}",
        f"- Categorical/object columns: {len(categorical_columns)}",
        "",
        "## Attack_label Distribution",
        dataframe_to_markdown(
            label_distribution if label_distribution is not None else pd.DataFrame(),
            "Attack_label column not found.",
        ),
        "",
        "## Attack_type Distribution",
        dataframe_to_markdown(
            attack_type_distribution if attack_type_distribution is not None else pd.DataFrame(),
            "Attack_type column not found.",
        ),
        "",
    ]
    REPORT_PATH.write_text("\n".join(report_sections), encoding="utf-8")

    print("\nSaved local outputs:")
    print(f"- {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"- {COLUMNS_PATH.relative_to(PROJECT_ROOT)}")
    if label_distribution is not None:
        print(f"- {LABEL_DISTRIBUTION_PATH.relative_to(PROJECT_ROOT)}")
    if attack_type_distribution is not None:
        print(f"- {ATTACK_TYPE_DISTRIBUTION_PATH.relative_to(PROJECT_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
