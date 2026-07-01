from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Step 2 creates cleaned raw and processed train/test data for later modeling.
# It does not modify the original CSV and does not train any model.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_RELATIVE_PATH = Path("data") / "ML-EdgeIIoT-dataset.csv"
DATASET_PATH = PROJECT_ROOT / DATASET_RELATIVE_PATH

REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

REPORT_PATH = REPORTS_DIR / "02_clean_preprocessing_report.md"
PROCESSED_DATA_PATH = RESULTS_DIR / "processed_data_clean.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor_clean.joblib"
DROPPED_COLUMNS_PATH = RESULTS_DIR / "clean_dropped_columns.csv"

TARGET_COLUMN = "Attack_label"
TEST_SIZE = 0.2
RANDOM_STATE = 42

HIGH_CARDINALITY_TEXT_COLUMNS = [
    "frame.time",
    "ip.src_host",
    "ip.dst_host",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "http.file_data",
    "http.request.full_uri",
    "http.request.uri.query",
    "tcp.options",
    "tcp.payload",
    "tcp.srcport",
    "tcp.dstport",
    "udp.port",
    "mqtt.msg",
]

SUSPICIOUS_LEAKAGE_PROXY_COLUMNS = [
    "mqtt.conack.flags",
    "mqtt.protoname",
    "mqtt.topic",
    "dns.qry.name.len",
    "http.request.version",
    "http.request.method",
    "http.referer",
]

CONSTANT_NEAR_CONSTANT_COLUMNS = [
    "icmp.unused",
    "http.tls_port",
    "dns.qry.type",
    "dns.retransmit_request_in",
    "mqtt.msg_decoded_as",
    "mbtcp.len",
    "mbtcp.trans_id",
    "mbtcp.unit_id",
    "dns.retransmit_request",
    "dns.retransmission",
    "icmp.transmit_timestamp",
    "dns.qry.qu",
    "udp.time_delta",
]

DROP_GROUPS = {
    "target metadata removed from features": ["Attack_type"],
    "high-cardinality/text-heavy": HIGH_CARDINALITY_TEXT_COLUMNS,
    "suspicious leakage/proxy categorical": SUSPICIOUS_LEAKAGE_PROXY_COLUMNS,
    "constant or near-constant": CONSTANT_NEAR_CONSTANT_COLUMNS,
}


def dataframe_to_report_block(dataframe: pd.DataFrame, empty_message: str) -> str:
    """Format a dataframe for markdown without optional pandas dependencies."""
    if dataframe.empty:
        return empty_message
    return f"```text\n{dataframe.to_string(index=False)}\n```"


def build_class_distribution(series: pd.Series, label: str) -> pd.DataFrame:
    """Return counts and percentages for a class label series."""
    counts = series.value_counts().sort_index()
    distribution = counts.rename_axis(TARGET_COLUMN).reset_index(name=f"{label}_count")
    distribution[f"{label}_percentage"] = (
        distribution[f"{label}_count"] / len(series) * 100
    ).round(4)
    return distribution


def collect_existing_drop_columns(columns: pd.Index) -> tuple[list[str], pd.DataFrame]:
    """Collect configured columns that are present and should be removed."""
    available_columns = set(columns)
    drop_columns = []
    dropped_records = []
    already_selected = set()

    for reason, configured_columns in DROP_GROUPS.items():
        for column in configured_columns:
            if column in available_columns and column not in already_selected:
                drop_columns.append(column)
                dropped_records.append({"column_name": column, "reason": reason})
                already_selected.add(column)

    dropped_columns = pd.DataFrame(
        dropped_records,
        columns=["column_name", "reason"],
    )
    return drop_columns, dropped_columns


def get_processed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Fetch transformed feature names when supported by the installed sklearn."""
    try:
        return preprocessor.get_feature_names_out().tolist()
    except Exception:
        return []


def main() -> int:
    if not DATASET_PATH.exists():
        print(f"Error: dataset file not found at {DATASET_RELATIVE_PATH}", file=sys.stderr)
        print("Run this script from the project after placing the dataset in data/.", file=sys.stderr)
        return 1

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {DATASET_RELATIVE_PATH}")
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    original_shape = df.shape

    if TARGET_COLUMN not in df.columns:
        print(f"Error: required target column '{TARGET_COLUMN}' was not found.", file=sys.stderr)
        return 1

    duplicate_count = int(df.duplicated().sum())
    df_clean = df.drop_duplicates().copy()
    shape_after_duplicates = df_clean.shape

    if df_clean[TARGET_COLUMN].isna().any():
        print(f"Error: target column '{TARGET_COLUMN}' contains missing values.", file=sys.stderr)
        print("Feature missing values are handled by the preprocessing pipeline.", file=sys.stderr)
        return 1

    y = df_clean[TARGET_COLUMN].copy()
    X = df_clean.drop(columns=[TARGET_COLUMN])

    drop_columns, dropped_columns = collect_existing_drop_columns(X.columns)
    X = X.drop(columns=drop_columns, errors="ignore")
    dropped_columns.to_csv(DROPPED_COLUMNS_PATH, index=False)

    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Any unusual remaining dtype is treated as categorical so it is encoded safely.
    known_columns = set(numeric_columns + categorical_columns)
    other_columns = [column for column in X.columns if column not in known_columns]
    categorical_columns.extend(other_columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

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

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_columns),
            ("categorical", categorical_transformer, categorical_columns),
        ],
        remainder="drop",
    )

    print("Fitting preprocessor on training data only.")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    processed_feature_names = get_processed_feature_names(preprocessor)

    processed_data = {
        "X_train_raw": X_train.copy(),
        "X_test_raw": X_test.copy(),
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "raw_feature_columns": X.columns.tolist(),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "processed_feature_names": processed_feature_names,
        "dropped_columns": dropped_columns.to_dict("records"),
        "dropped_column_names": drop_columns,
        "target_column": TARGET_COLUMN,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    joblib.dump(processed_data, PROCESSED_DATA_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    train_distribution = build_class_distribution(y_train, "train")
    test_distribution = build_class_distribution(y_test, "test")

    grouped_drop_sections = []
    for reason in DROP_GROUPS:
        group = dropped_columns[dropped_columns["reason"] == reason]
        grouped_drop_sections.extend(
            [
                f"### {reason}",
                dataframe_to_report_block(group[["column_name"]], "No configured columns from this group were present."),
                "",
            ]
        )

    missing_feature_values = int(X.isna().sum().sum())
    processed_feature_count = X_train_processed.shape[1]

    report_sections = [
        "# Step 2 Clean Preprocessing Report",
        "",
        "This is the final cleaned preprocessing used for later model training. "
        "It removes exact duplicate rows, excludes configured high-risk feature columns, "
        "splits the data with stratification, fits preprocessing only on the training data, "
        "and does not train any model or modify the original dataset.",
        "",
        "## Dataset Path",
        f"`{DATASET_RELATIVE_PATH}`",
        "",
        "## Dataset Shapes",
        f"- Original dataset shape: {original_shape}",
        f"- Shape after duplicate removal: {shape_after_duplicates}",
        f"- Duplicates removed: {duplicate_count}",
        "",
        "## Target",
        f"- Target column used: `{TARGET_COLUMN}`",
        "",
        "## Dropped Columns",
        *grouped_drop_sections,
        "## Final Raw Features",
        f"- Final raw feature count before preprocessing: {X.shape[1]}",
        f"- Numeric feature count: {len(numeric_columns)}",
        f"- Categorical feature count: {len(categorical_columns)}",
        f"- Missing feature values before imputation: {missing_feature_values}",
        "",
        "## Processed Features",
        f"- Processed feature count: {processed_feature_count}",
        "",
        "## Train/Test Shapes",
        f"- X_train raw shape: {X_train.shape}",
        f"- X_test raw shape: {X_test.shape}",
        f"- X_train processed shape: {X_train_processed.shape}",
        f"- X_test processed shape: {X_test_processed.shape}",
        f"- y_train shape: {y_train.shape}",
        f"- y_test shape: {y_test.shape}",
        "",
        "## Train Class Distribution",
        dataframe_to_report_block(train_distribution, "No train class distribution available."),
        "",
        "## Test Class Distribution",
        dataframe_to_report_block(test_distribution, "No test class distribution available."),
        "",
        "## Saved Outputs",
        f"- `{PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}`",
        f"- `{PREPROCESSOR_PATH.relative_to(PROJECT_ROOT)}`",
        f"- `{DROPPED_COLUMNS_PATH.relative_to(PROJECT_ROOT)}`",
        "",
        "The saved processed data file includes both raw cleaned train/test data and "
        "processed train/test matrices. Cross-validation can therefore fit preprocessing "
        "inside each fold, while final training can use the processed full train/test split.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(report_sections), encoding="utf-8")

    print("\nPreprocessing complete.")
    print(f"Original shape: {original_shape}")
    print(f"Shape after duplicate removal: {shape_after_duplicates}")
    print(f"Duplicates removed: {duplicate_count}")
    print(f"Final raw feature count: {X.shape[1]}")
    print(f"Processed feature count: {processed_feature_count}")
    print(f"X_train processed shape: {X_train_processed.shape}")
    print(f"X_test processed shape: {X_test_processed.shape}")
    print("\nSaved local outputs:")
    print(f"- {PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}")
    print(f"- {PREPROCESSOR_PATH.relative_to(PROJECT_ROOT)}")
    print(f"- {DROPPED_COLUMNS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"- {REPORT_PATH.relative_to(PROJECT_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
