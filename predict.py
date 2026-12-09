"""Breast Cancer Classification - Prediction Script.

Loads the saved scikit-learn Pipeline (`models/breast_cancer_pipeline.joblib`),
validates that inputs contain exactly 30 finite numerical features in the exact
dataset feature order, and outputs predicted class (0 = malignant, 1 = benign),
readable label, and class probabilities.

Usage examples:
    python predict.py
    python predict.py --sample-index 10
    python predict.py --csv sample_inputs.csv
    python predict.py --values 17.99 10.38 122.8 ... (30 numbers)
"""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "breast_cancer_pipeline.joblib"
TARGET_NAMES = {0: "malignant", 1: "benign"}


def get_expected_feature_names(pipeline: Pipeline | None = None) -> list[str]:
    """Return the exact 30 feature names in the order expected by the pipeline."""
    if pipeline is not None and hasattr(pipeline, "feature_names_in_"):
        return [str(col) for col in pipeline.feature_names_in_]
    return [str(col) for col in load_breast_cancer(as_frame=True).feature_names]


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the saved joblib Pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{model_path}'. "
            "Run 'python train.py' first to train and export the pipeline."
        )
    pipeline = joblib.load(model_path)
    return pipeline


def validate_features_dataframe(
    df: pd.DataFrame,
    expected_features: list[str],
    check_column_names: bool = True,
) -> pd.DataFrame:
    """Validate that input data has non-empty rows, 30 finite numeric features,
    no missing values, and matches the expected dataset feature order.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if df.shape[0] == 0:
        raise ValueError("Input contains 0 rows. At least 1 sample row is required.")

    expected_count = len(expected_features)
    if df.shape[1] != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} features, but received {df.shape[1]}."
        )

    if check_column_names:
        actual_cols = [str(col) for col in df.columns]
        if actual_cols != expected_features:
            raise ValueError(
                "Input feature names/order do not match the trained pipeline.\n"
                f"Expected order starts with: {expected_features[:5]} ...\n"
                f"Received order starts with: {actual_cols[:5]} ..."
            )

    validated = pd.DataFrame(index=df.index)
    for idx, col_name in enumerate(expected_features):
        series = df.iloc[:, idx]

        # Reject boolean values explicitly (since bool is a subclass of int in Python).
        if pd.api.types.is_bool_dtype(series) or series.apply(
            lambda v: isinstance(v, (bool, np.bool_))
        ).any():
            raise ValueError(
                f"Invalid boolean value in feature '{col_name}'. "
                "All 30 features must be numeric."
            )

        if series.isna().any():
            missing_rows = df.index[series.isna()].tolist()
            raise ValueError(
                f"Missing (NaN/empty) value detected in feature '{col_name}' "
                f"at row(s): {missing_rows}."
            )

        try:
            numeric_col = pd.to_numeric(series, errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Non-numeric value detected in feature '{col_name}': {exc}"
            ) from exc

        if numeric_col.isna().any():
            raise ValueError(
                f"Missing (NaN) value detected in feature '{col_name}' after parsing."
            )

        if not np.isfinite(numeric_col.to_numpy()).all():
            raise ValueError(
                f"Non-finite value (inf/-inf) detected in feature '{col_name}'."
            )

        validated[col_name] = numeric_col

    return validated


def parse_values_input(raw_values: list[str], expected_features: list[str]) -> pd.DataFrame:
    """Parse CLI --values tokens (space- or comma-separated) into a 1-row DataFrame."""
    tokens: list[str] = []
    for item in raw_values:
        # Support either space-separated numbers or a comma-separated string.
        parts = [part.strip() for part in item.split(",")]
        tokens.extend(parts)

    if len(tokens) != len(expected_features):
        raise ValueError(
            f"Expected exactly {len(expected_features)} feature values, "
            f"but received {len(tokens)}."
        )

    parsed_row = []
    for feat_name, token in zip(expected_features, tokens):
        if token == "" or token.lower() in {"na", "nan", "null", "none"}:
            raise ValueError(
                f"Missing value ('{token}') provided for feature '{feat_name}'."
            )
        try:
            val = float(token)
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric value '{token}' provided for feature '{feat_name}'."
            ) from exc
        if not np.isfinite(val):
            raise ValueError(
                f"Non-finite value '{token}' provided for feature '{feat_name}'."
            )
        parsed_row.append(val)

    return pd.DataFrame([parsed_row], columns=expected_features)


def predict_samples(
    X_input: pd.DataFrame | np.ndarray | list[list[float]] | list[float],
    model_path: Path = DEFAULT_MODEL_PATH,
    check_column_names: bool = True,
) -> pd.DataFrame:
    """Validate input features and return predictions and class probabilities."""
    pipeline = load_model(model_path)
    expected_features = get_expected_feature_names(pipeline)

    if isinstance(X_input, pd.DataFrame):
        df = X_input.copy()
        validate_cols = check_column_names
    else:
        arr = np.asarray(X_input, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(
                f"Expected a 1D or 2D array-like input, but got {arr.ndim}D input."
            )
        if arr.shape[1] != len(expected_features):
            raise ValueError(
                f"Expected exactly {len(expected_features)} features, "
                f"but received {arr.shape[1]}."
            )
        df = pd.DataFrame(arr, columns=expected_features)
        validate_cols = False

    validated_df = validate_features_dataframe(
        df,
        expected_features=expected_features,
        check_column_names=validate_cols,
    )

    predicted_classes = pipeline.predict(validated_df)
    probabilities = pipeline.predict_proba(validated_df)

    # Map probabilities explicitly using pipeline.classes_ so column order is always safe.
    class_list = list(pipeline.classes_)
    idx_malignant = class_list.index(0)
    idx_benign = class_list.index(1)

    results = pd.DataFrame(
        {
            "predicted_class": predicted_classes.astype(int),
            "predicted_label": [TARGET_NAMES[int(c)] for c in predicted_classes],
            "prob_malignant": np.round(probabilities[:, idx_malignant], 4),
            "prob_benign": np.round(probabilities[:, idx_benign], 4),
        },
        index=validated_df.index,
    )
    return results


def load_csv_for_prediction(
    csv_path: Path, expected_features: list[str]
) -> pd.DataFrame:
    """Load a CSV file and prepare it for strict 30-feature validation."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: '{csv_path}'")
    if csv_path.is_dir():
        raise ValueError(f"Expected a CSV file path, but got a directory: '{csv_path}'")

    try:
        df = pd.read_csv(csv_path, keep_default_na=True)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file '{csv_path}' is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file '{csv_path}': {exc}") from exc

    return validate_features_dataframe(
        df, expected_features=expected_features, check_column_names=True
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for predict.py."""
    parser = argparse.ArgumentParser(
        description="Predict breast cancer diagnosis (0=malignant, 1=benign) "
        "using the saved scikit-learn Pipeline."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved joblib pipeline.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--sample-index",
        type=int,
        default=None,
        help="Predict on a sample row index (0-568) from load_breast_cancer().",
    )
    group.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to a CSV file containing the 30 feature columns in exact order.",
    )
    group.add_argument(
        "--values",
        nargs="+",
        default=None,
        help="Exactly 30 numeric feature values (space- or comma-separated).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for predict.py."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        pipeline = load_model(args.model)
        expected_features = get_expected_feature_names(pipeline)

        if args.csv is not None:
            input_df = load_csv_for_prediction(args.csv, expected_features)
            results = predict_samples(
                input_df, model_path=args.model, check_column_names=True
            )
            print(f"Predictions for CSV: {args.csv}")
            print(results.to_string())
            return 0

        if args.values is not None:
            input_df = parse_values_input(args.values, expected_features)
            results = predict_samples(
                input_df, model_path=args.model, check_column_names=True
            )
            row = results.iloc[0]
            print("Prediction for provided 30 feature values:")
            print(
                f"  Predicted Class:   {row['predicted_class']} ({row['predicted_label']})\n"
                f"  P(malignant = 0):  {row['prob_malignant']:.4f}\n"
                f"  P(benign    = 1):  {row['prob_benign']:.4f}"
            )
            return 0

        # Default mode: run a sample prediction from load_breast_cancer()
        sample_idx = 0 if args.sample_index is None else args.sample_index
        dataset = load_breast_cancer(as_frame=True)
        n_rows = len(dataset.data)
        if sample_idx < 0 or sample_idx >= n_rows:
            raise ValueError(
                f"--sample-index must be between 0 and {n_rows - 1}, got {sample_idx}."
            )

        sample_df = dataset.data.iloc[[sample_idx]]
        true_class = int(dataset.target.iloc[sample_idx])
        results = predict_samples(
            sample_df, model_path=args.model, check_column_names=True
        )
        row = results.iloc[0]

        print(f"Sample Prediction (dataset index {sample_idx}):")
        print(f"  True Class:        {true_class} ({TARGET_NAMES[true_class]})")
        print(
            f"  Predicted Class:   {row['predicted_class']} ({row['predicted_label']})"
        )
        print(f"  P(malignant = 0):  {row['prob_malignant']:.4f}")
        print(f"  P(benign    = 1):  {row['prob_benign']:.4f}")
        return 0

    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
