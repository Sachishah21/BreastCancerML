"""Breast Cancer Classification - Training & Evaluation Script.

Implements:
- Stage 1: Reproducible dataset loading & Exploratory Data Analysis (EDA)
- Stage 2: Stratified train-test split, leakage-free Pipelines (Dummy, Logistic
  Regression, Random Forest), 5-fold Stratified Cross-Validation on training
  data only, and CV-based model selection.
- Stage 3: Final evaluation on the untouched test set, confusion matrix & ROC
  curve generation, error analysis on misclassified samples, and saving the
  fitted complete Pipeline with joblib.
"""

import json
from pathlib import Path
import matplotlib

# Use a non-interactive backend so plots save cleanly when run from the CLI.
matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "breast_cancer_pipeline.joblib"


def load_dataset() -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Load the Breast Cancer Wisconsin dataset as a DataFrame and Series."""
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()
    feature_names = list(dataset.feature_names)
    target_names = list(dataset.target_names)  # ['malignant', 'benign'] -> 0, 1
    return X, y, feature_names, target_names


def run_eda(
    X: pd.DataFrame,
    y: pd.Series,
    target_names: list[str],
    outputs_dir: Path,
) -> None:
    """Perform Exploratory Data Analysis and save EDA plots to disk."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STAGE 1: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    print(f"Dataset shape (rows, features): {X.shape}")
    print(f"Target mapping: 0 = {target_names[0]}, 1 = {target_names[1]}")

    missing_total = int(X.isna().sum().sum()) + int(y.isna().sum())
    duplicate_rows = int(X.duplicated().sum())
    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    print(f"Total missing values: {missing_total}")
    print(f"Duplicate feature rows: {duplicate_rows}")
    print(f"Non-numeric feature columns: {len(non_numeric_cols)}")

    class_counts = y.value_counts().sort_index()
    class_props = (y.value_counts(normalize=True).sort_index() * 100).round(2)
    print("\nClass distribution:")
    for label_idx, count in class_counts.items():
        print(
            f"  Class {label_idx} ({target_names[label_idx]}): "
            f"{count} samples ({class_props[label_idx]:.2f}%)"
        )

    print("\nSummary statistics (first 5 features):")
    print(X.iloc[:, :5].describe().T[["mean", "std", "min", "50%", "max"]].round(3))

    correlations = X.apply(lambda col: col.corr(y))
    top_corr_features = (
        correlations.abs().sort_values(ascending=False).head(6).index.tolist()
    )
    print("\nTop 6 features by absolute correlation with target (0=malignant, 1=benign):")
    for feat in top_corr_features:
        print(f"  {feat:28s}: r = {correlations[feat]:+.4f}")

    # Plot 1: Class distribution bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [f"{idx} ({target_names[idx]})" for idx in class_counts.index]
    colors = ["#d95f02", "#1b9e77"]
    bars = ax.bar(labels, class_counts.values, color=colors, edgecolor="black")
    ax.set_title("Breast Cancer Dataset Class Distribution")
    ax.set_ylabel("Number of Samples")
    ax.set_ylim(0, max(class_counts.values) * 1.15)
    for bar, count in zip(bars, class_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 6,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(outputs_dir / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Histograms of the top 6 correlated features split by class
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    malignant_mask = y == 0
    benign_mask = y == 1

    for ax, feat in zip(axes, top_corr_features):
        ax.hist(
            X.loc[malignant_mask, feat],
            bins=20,
            alpha=0.6,
            label="Malignant (0)",
            color="#d95f02",
        )
        ax.hist(
            X.loc[benign_mask, feat],
            bins=20,
            alpha=0.6,
            label="Benign (1)",
            color="#1b9e77",
        )
        ax.set_title(feat)
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    fig.suptitle("Top 6 Correlated Features by Diagnosis Class", fontsize=13)
    fig.tight_layout()
    fig.savefig(outputs_dir / "eda_feature_distributions.png", dpi=150)
    plt.close(fig)

    # Plot 3: Correlation heatmap of top 10 features + target
    top_10_features = (
        correlations.abs().sort_values(ascending=False).head(10).index.tolist()
    )
    corr_df = X[top_10_features].copy()
    corr_df["target"] = y
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_labels = corr_matrix.columns.tolist()
    ax.set_xticks(range(len(tick_labels)))
    ax.set_yticks(range(len(tick_labels)))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(tick_labels, fontsize=8)
    ax.set_title("Correlation Matrix (Top 10 Features & Target)")

    for i in range(len(tick_labels)):
        for j in range(len(tick_labels)):
            val = corr_matrix.values[i, j]
            text_color = "white" if abs(val) > 0.6 else "black"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7,
            )

    fig.tight_layout()
    fig.savefig(outputs_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved EDA plots to: {outputs_dir}")


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    target_names: list[str],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train-test split before any preprocessing."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    print("\n" + "=" * 70)
    print("STAGE 2: STRATIFIED TRAIN-TEST SPLIT")
    print("=" * 70)
    print(f"X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
    print(f"X_test  shape: {X_test.shape} | y_test  shape: {y_test.shape}")

    for split_name, y_split in [("Train", y_train), ("Test", y_test)]:
        counts = y_split.value_counts().sort_index()
        props = (y_split.value_counts(normalize=True).sort_index() * 100).round(2)
        summary = ", ".join(
            f"{idx} ({target_names[idx]}): {counts[idx]} ({props[idx]:.2f}%)"
            for idx in counts.index
        )
        print(f"  {split_name:5s} class distribution -> {summary}")

    return X_train, X_test, y_train, y_test


def build_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Build leakage-free scikit-learn Pipelines for baseline and candidate models."""
    pipelines = {
        "Dummy Baseline": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=1000, random_state=random_state),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200, random_state=random_state
                    ),
                ),
            ]
        ),
    }
    return pipelines


def run_cross_validation(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate all models with identical 5-fold StratifiedKFold on training data only."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Explicitly configure scorers for malignant class (pos_label=0) as well as macro/overall metrics.
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "f1_malignant": make_scorer(f1_score, pos_label=0, zero_division=0),
        "precision_malignant": make_scorer(
            precision_score, pos_label=0, zero_division=0
        ),
        "recall_malignant": make_scorer(recall_score, pos_label=0),
        "roc_auc": "roc_auc",
    }

    rows = []
    for model_name, pipeline in pipelines.items():
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        rows.append(
            {
                "Model": model_name,
                "Accuracy_Mean": cv_out["test_accuracy"].mean(),
                "Accuracy_Std": cv_out["test_accuracy"].std(),
                "F1_Macro_Mean": cv_out["test_f1_macro"].mean(),
                "F1_Macro_Std": cv_out["test_f1_macro"].std(),
                "F1_Malignant_Mean": cv_out["test_f1_malignant"].mean(),
                "F1_Malignant_Std": cv_out["test_f1_malignant"].std(),
                "Precision_Malignant_Mean": cv_out["test_precision_malignant"].mean(),
                "Precision_Malignant_Std": cv_out["test_precision_malignant"].std(),
                "Recall_Malignant_Mean": cv_out["test_recall_malignant"].mean(),
                "Recall_Malignant_Std": cv_out["test_recall_malignant"].std(),
                "ROC_AUC_Mean": cv_out["test_roc_auc"].mean(),
                "ROC_AUC_Std": cv_out["test_roc_auc"].std(),
            }
        )

    cv_df = pd.DataFrame(rows)

    print("\n" + "=" * 70)
    print("STAGE 2: 5-FOLD STRATIFIED CROSS-VALIDATION (TRAINING SET ONLY)")
    print("=" * 70)
    print(
        f"Using identical StratifiedKFold(n_splits={n_splits}, shuffle=True, "
        f"random_state={random_state}) across all models."
    )

    display_df = pd.DataFrame(
        {
            "Model": cv_df["Model"],
            "Accuracy": cv_df.apply(
                lambda r: f"{r['Accuracy_Mean']:.4f} ± {r['Accuracy_Std']:.4f}", axis=1
            ),
            "F1 (Macro)": cv_df.apply(
                lambda r: f"{r['F1_Macro_Mean']:.4f} ± {r['F1_Macro_Std']:.4f}", axis=1
            ),
            "F1 (Malignant=0)": cv_df.apply(
                lambda r: f"{r['F1_Malignant_Mean']:.4f} ± {r['F1_Malignant_Std']:.4f}",
                axis=1,
            ),
            "Recall (Malignant=0)": cv_df.apply(
                lambda r: f"{r['Recall_Malignant_Mean']:.4f} ± {r['Recall_Malignant_Std']:.4f}",
                axis=1,
            ),
            "Precision (Malignant=0)": cv_df.apply(
                lambda r: f"{r['Precision_Malignant_Mean']:.4f} ± {r['Precision_Malignant_Std']:.4f}",
                axis=1,
            ),
            "ROC-AUC": cv_df.apply(
                lambda r: f"{r['ROC_AUC_Mean']:.4f} ± {r['ROC_AUC_Std']:.4f}", axis=1
            ),
        }
    )
    print("\n" + display_df.to_string(index=False))
    return cv_df


def select_best_model(cv_df: pd.DataFrame) -> str:
    """Select the best candidate model strictly from training CV results.

    Prioritizes malignant-class recall (pos_label=0) because false negatives
    (missing a malignant tumor) carry the highest clinical risk, using mean CV
    macro F1 and ROC-AUC as tie-breakers. Excludes the Dummy Baseline.
    """
    candidates = cv_df[cv_df["Model"] != "Dummy Baseline"].copy()
    candidates = candidates.sort_values(
        by=["Recall_Malignant_Mean", "F1_Macro_Mean", "ROC_AUC_Mean"],
        ascending=[False, False, False],
    )
    best_row = candidates.iloc[0]
    best_model_name = str(best_row["Model"])

    print("\n" + "-" * 70)
    print("MODEL SELECTION (BASED STRICTLY ON TRAINING CV)")
    print("-" * 70)
    print(f"Selected model: {best_model_name}")
    print(
        f"  Mean CV Recall (Malignant=0): {best_row['Recall_Malignant_Mean']:.4f} "
        f"(± {best_row['Recall_Malignant_Std']:.4f})"
    )
    print(
        f"  Mean CV F1 (Macro):           {best_row['F1_Macro_Mean']:.4f} "
        f"(± {best_row['F1_Macro_Std']:.4f})"
    )
    print(
        f"  Mean CV ROC-AUC:              {best_row['ROC_AUC_Mean']:.4f} "
        f"(± {best_row['ROC_AUC_Std']:.4f})"
    )
    return best_model_name


def evaluate_and_analyze_test(
    best_model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_names: list[str],
    outputs_dir: Path,
) -> dict:
    """Fit the selected pipeline on the full training set, evaluate once on the
    untouched test set, plot confusion matrix and ROC curve, and run error analysis.
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Fit on full training data
    pipeline.fit(X_train, y_train)

    # Single final evaluation on the untouched test set
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)
    y_proba_benign = y_proba[:, 1]
    y_proba_malignant = y_proba[:, 0]

    # Overall and benign-positive metrics
    acc = accuracy_score(y_test, y_pred)
    prec_benign = precision_score(y_test, y_pred, pos_label=1)
    rec_benign = recall_score(y_test, y_pred, pos_label=1)
    f1_benign = f1_score(y_test, y_pred, pos_label=1)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    roc_auc = roc_auc_score(y_test, y_proba_benign)

    # Explicit malignant-class metrics (pos_label=0)
    prec_malignant = precision_score(y_test, y_pred, pos_label=0)
    rec_malignant = recall_score(y_test, y_pred, pos_label=0)
    f1_malignant = f1_score(y_test, y_pred, pos_label=0)

    # Confusion matrix with explicit label order [0=malignant, 1=benign]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    true_malignant = int(cm[0, 0])
    malignant_pred_as_benign = int(cm[0, 1])  # False negatives for malignant class
    benign_pred_as_malignant = int(cm[1, 0])  # False positives for malignant class
    true_benign = int(cm[1, 1])

    print("\n" + "=" * 70)
    print(f"STAGE 3: FINAL TEST SET EVALUATION ({best_model_name})")
    print("=" * 70)
    print(f"Accuracy:                 {acc:.4f}")
    print(f"Precision (Benign=1):     {prec_benign:.4f}")
    print(f"Recall (Benign=1):        {rec_benign:.4f}")
    print(f"F1-Score (Benign=1):      {f1_benign:.4f}")
    print(f"F1-Score (Macro):         {f1_macro:.4f}")
    print(f"ROC-AUC:                  {roc_auc:.4f}")
    print("-" * 70)
    print("Explicit Malignant-Class Metrics (pos_label=0):")
    print(f"  Precision (Malignant=0): {prec_malignant:.4f}")
    print(f"  Recall    (Malignant=0): {rec_malignant:.4f}")
    print(f"  F1-Score  (Malignant=0): {f1_malignant:.4f}")
    print("-" * 70)
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[f"0 ({target_names[0]})", f"1 ({target_names[1]})"],
            digits=4,
        )
    )
    print("Confusion Matrix (rows=True, cols=Predicted):")
    print(f"  True Malignant (0) -> Pred Malignant (0): {true_malignant}")
    print(
        f"  True Malignant (0) -> Pred Benign    (1): {malignant_pred_as_benign} "
        "[Malignant cases incorrectly predicted as benign]"
    )
    print(
        f"  True Benign    (1) -> Pred Malignant (0): {benign_pred_as_malignant} "
        "[Benign cases incorrectly predicted as malignant]"
    )
    print(f"  True Benign    (1) -> Pred Benign    (1): {true_benign}")

    # Plot 4: Clearly labelled Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    class_labels = ["Malignant (0)", "Benign (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_labels)
    ax.set_yticklabels(class_labels)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix - {best_model_name} (Test Set, n={len(y_test)})")

    threshold = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=color,
                fontsize=15,
                fontweight="bold",
            )

    fig.tight_layout()
    cm_path = outputs_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # Plot 5: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba_benign, pos_label=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        fpr,
        tpr,
        color="#1b9e77",
        linewidth=2,
        label=f"{best_model_name} (ROC-AUC = {roc_auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Chance (0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(f"ROC Curve - {best_model_name} (Test Set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    roc_path = outputs_dir / "roc_curve.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    # Error analysis on misclassified test samples
    misclassified_mask = y_pred != y_test.to_numpy()
    misclassified_indices = X_test.index[misclassified_mask].tolist()

    # Compute training-set z-scores to understand how unusual misclassified samples are
    train_means = X_train.mean()
    train_stds = X_train.std().replace(0, 1.0)

    print("\n" + "-" * 70)
    print(f"ERROR ANALYSIS ({len(misclassified_indices)} MISCLASSIFIED TEST SAMPLES)")
    print("-" * 70)

    error_records = []
    for idx in misclassified_indices:
        pos = X_test.index.get_loc(idx)
        true_lbl = int(y_test.iloc[pos])
        pred_lbl = int(y_pred[pos])
        p_mal = float(y_proba_malignant[pos])
        p_ben = float(y_proba_benign[pos])

        z_scores = (X_test.loc[idx] - train_means) / train_stds
        top_z_feats = z_scores.abs().sort_values(ascending=False).head(3).index.tolist()
        top_deviations = {
            feat: {
                "value": round(float(X_test.loc[idx, feat]), 4),
                "train_z_score": round(float(z_scores[feat]), 2),
            }
            for feat in top_z_feats
        }

        error_type = (
            "False Negative (Malignant predicted as Benign)"
            if true_lbl == 0 and pred_lbl == 1
            else "False Positive (Benign predicted as Malignant)"
        )
        print(
            f"Sample index {idx:3d} | {error_type}\n"
            f"  True: {true_lbl} ({target_names[true_lbl]}) | "
            f"Pred: {pred_lbl} ({target_names[pred_lbl]}) | "
            f"P(malignant=0)={p_mal:.4f}, P(benign=1)={p_ben:.4f}"
        )
        dev_str = ", ".join(
            f"{feat}={info['value']} (z={info['train_z_score']:+.2f})"
            for feat, info in top_deviations.items()
        )
        print(f"  Largest z-score deviations vs train mean: {dev_str}")

        error_records.append(
            {
                "dataset_index": int(idx),
                "true_label": true_lbl,
                "true_name": target_names[true_lbl],
                "predicted_label": pred_lbl,
                "predicted_name": target_names[pred_lbl],
                "error_type": error_type,
                "prob_malignant": round(p_mal, 4),
                "prob_benign": round(p_ben, 4),
                "top_feature_deviations": top_deviations,
            }
        )

    print(f"\nSaved evaluation plots to: {cm_path.name}, {roc_path.name}")

    return {
        "selected_model": best_model_name,
        "test_samples": int(len(y_test)),
        "metrics": {
            "accuracy": round(float(acc), 4),
            "precision_benign_1": round(float(prec_benign), 4),
            "recall_benign_1": round(float(rec_benign), 4),
            "f1_benign_1": round(float(f1_benign), 4),
            "f1_macro": round(float(f1_macro), 4),
            "roc_auc": round(float(roc_auc), 4),
            "precision_malignant_0": round(float(prec_malignant), 4),
            "recall_malignant_0": round(float(rec_malignant), 4),
            "f1_malignant_0": round(float(f1_malignant), 4),
        },
        "confusion_matrix": {
            "labels": ["0 (malignant)", "1 (benign)"],
            "matrix": cm.tolist(),
            "true_malignant": true_malignant,
            "malignant_incorrectly_predicted_as_benign": malignant_pred_as_benign,
            "benign_incorrectly_predicted_as_malignant": benign_pred_as_malignant,
            "true_benign": true_benign,
        },
        "misclassified_count": int(len(error_records)),
        "misclassified_samples": error_records,
    }


def save_pipeline(pipeline: Pipeline, model_path: Path) -> None:
    """Save the fitted complete sklearn Pipeline to disk using joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"\nSaved complete fitted pipeline to: {model_path}")


def main() -> None:
    """Run Stages 1, 2, and 3 of the breast cancer classification workflow."""
    X, y, feature_names, target_names = load_dataset()
    run_eda(X, y, target_names, OUTPUTS_DIR)

    # Split first; X_test and y_test remain untouched throughout CV & model selection.
    X_train, X_test, y_train, y_test = split_data(X, y, target_names)
    pipelines = build_pipelines()
    cv_df = run_cross_validation(pipelines, X_train, y_train)
    best_model_name = select_best_model(cv_df)

    # Stage 3: Fit selected pipeline on full training set, evaluate once on test set, and save.
    best_pipeline = pipelines[best_model_name]
    test_summary = evaluate_and_analyze_test(
        best_model_name=best_model_name,
        pipeline=best_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        target_names=target_names,
        outputs_dir=OUTPUTS_DIR,
    )
    save_pipeline(best_pipeline, MODEL_PATH)

    summary_payload = {
        "random_state": RANDOM_STATE,
        "dataset_shape": list(X.shape),
        "feature_names": feature_names,
        "target_names": target_names,
        "cv_results": cv_df.round(4).to_dict(orient="records"),
        "test_evaluation": test_summary,
        "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
    }
    summary_path = OUTPUTS_DIR / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Saved structured metrics summary to: {summary_path}")


if __name__ == "__main__":
    main()
