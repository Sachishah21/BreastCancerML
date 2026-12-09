# Breast Cancer Classification

End-to-end binary classification project built on `sklearn.datasets.load_breast_cancer()` using reproducible, leakage-free scikit-learn Pipelines.

## Project Overview & Objective

The objective is to classify breast mass cell nuclei measurements as **malignant (`0`)** or **benign (`1`)** while prioritizing clinical safety—specifically tracking **malignant-class recall (`pos_label=0`)** so cancerous cases are not missed, alongside overall F1 and ROC-AUC.

## Dataset Details & Target Mapping

- **Source:** `sklearn.datasets.load_breast_cancer(as_frame=True)` (Wisconsin Diagnostic Breast Cancer dataset)
- **Shape:** `569` samples × `30` continuous numerical features (mean, standard error, and worst/largest values across 10 cell nucleus properties)
- **Target Mapping:**
  - `0` → **`malignant`**: `212` samples (`37.26%`)
  - `1` → **`benign`**: `357` samples (`62.74%`)

## Project Structure

```text
.
├── requirements.txt                  # Python dependencies
├── train.py                          # EDA, stratified split, 5-fold CV, test eval, error analysis, joblib export
├── predict.py                        # CLI & module inference script with strict 30-feature validation
├── README.md                         # Project documentation and verified results
├── models/
│   └── breast_cancer_pipeline.joblib # Saved complete fitted Pipeline
└── outputs/
    ├── eda_class_distribution.png
    ├── eda_feature_distributions.png
    ├── eda_correlation_heatmap.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── metrics_summary.json
```

## Installation & Execution

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train, Evaluate, and Export Pipeline

```bash
python train.py
```

This runs EDA, performs the stratified 80/20 split, executes 5-fold Stratified Cross-Validation on the training set only, evaluates the CV-selected pipeline once on the held-out test set, runs error analysis, saves plots and `metrics_summary.json` to `outputs/`, and exports `models/breast_cancer_pipeline.joblib`.

### 3. Run Inference (`predict.py`)

```bash
# Built-in sample prediction (defaults to dataset index 0)
python predict.py
python predict.py --sample-index 10

# Batch prediction from a CSV file (must contain all 30 features in exact dataset order)
python predict.py --csv path/to/samples.csv

# Single prediction from 30 space- or comma-separated numerical values
python predict.py --values 17.99 10.38 122.8 ...
```

## EDA Observations

- **Data Quality:** `0` missing values, `0` duplicate feature rows, and `0` non-numeric columns.
- **Class Imbalance:** Moderate imbalance (`37.26%` malignant vs. `62.74%` benign), handled via stratified splitting and stratified cross-validation.
- **Strongest Correlations with Target (`0 = malignant`, `1 = benign`):**
  - `worst concave points`: `r = -0.7936`
  - `worst perimeter`: `r = -0.7829`
  - `mean concave points`: `r = -0.7766`
  - `worst radius`: `r = -0.7765`
  - `mean perimeter`: `r = -0.7426`
  - `worst area`: `r = -0.7338`
  *(Negative correlation indicates larger size and concavity values are associated with `0 = malignant`.)*

### Key EDA Insights

**Five informative features:**
1. `worst concave points` — Correlation with target: -0.7936
2. `worst perimeter` — Correlation with target: -0.7829
3. `mean concave points` — Correlation with target: -0.7766
4. `worst radius` — Correlation with target: -0.7765
5. `mean perimeter` — Correlation with target: -0.7426

**Two observations:**

1. The dataset has a moderate class imbalance: 212 malignant samples (37.26%) and 357 benign samples (62.74%). Therefore, stratified splitting and cross-validation were used to preserve class proportions.

2. Features related to tumor size and shape, particularly perimeter, radius, and concave points, show strong negative correlations with the target. Since malignant is encoded as 0, higher values of these features are associated with malignant cases.

## Preprocessing & Leakage Prevention

- **Split Before Preprocessing:** Data is split into **80% training (`455` samples)** and **20% test (`114` samples)** using `train_test_split(..., stratify=y, random_state=42)` before any scaling or imputation:
  - Train distribution: `170` malignant (`37.36%`), `285` benign (`62.64%`)
  - Test distribution: `42` malignant (`36.84%`), `72` benign (`63.16%`)
- **Pipeline Encapsulation:** `SimpleImputer(strategy="median")` and (for Logistic Regression) `StandardScaler()` live inside each model's `sklearn.pipeline.Pipeline`. During 5-fold CV, statistics are fit strictly on each training fold and applied to the validation fold, preventing data leakage.
- **Strict Test Isolation:** `X_test` and `y_test` are never touched during cross-validation or model selection.

## Models Compared & 5-Fold Stratified Cross-Validation Results

All models were evaluated on the training set (`455` samples) using identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits, with malignant-class metrics explicitly computed using `pos_label=0`:

| Model | Accuracy | F1 (Macro) | F1 (Malignant=0) | Recall (Malignant=0) | Precision (Malignant=0) | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Dummy Baseline** (`most_frequent`) | `0.6264 ± 0.0000` | `0.3851 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.5000 ± 0.0000` |
| **Logistic Regression** | `0.9780 ± 0.0098` | `0.9764 ± 0.0106` | `0.9703 ± 0.0135` | `0.9647 ± 0.0288` | `0.9770 ± 0.0214` | `0.9959 ± 0.0050` |
| **Random Forest** (`n_estimators=200`) | `0.9626 ± 0.0179` | `0.9602 ± 0.0188` | `0.9503 ± 0.0229` | `0.9529 ± 0.0300` | `0.9493 ± 0.0405` | `0.9894 ± 0.0086` |

### Model Selection Reasoning

**Logistic Regression** was selected strictly from cross-validation results because it achieved the highest mean CV **Malignant Recall (`0.9647`)**, highest **Macro F1 (`0.9764`)**, highest **Malignant F1 (`0.9703`)**, highest **ROC-AUC (`0.9959`)**, and lower variance across folds than Random Forest. On 30 standardized continuous features, a regularized linear boundary generalizes effectively while remaining interpretable.

## Final Test Set Evaluation & Confusion Matrix

Evaluated **once** on the untouched held-out test set (`n = 114`):

| Metric | Score |
|---|---:|
| **Accuracy** | `0.9825` |
| **Precision (`Benign=1`)** | `0.9861` |
| **Recall (`Benign=1`)** | `0.9861` |
| **F1-Score (`Benign=1`)** | `0.9861` |
| **F1-Score (`Macro`)** | `0.9812` |
| **ROC-AUC** | `0.9954` |
| **Malignant Precision (`pos_label=0`)** | `0.9762` |
| **Malignant Recall (`pos_label=0`)** | `0.9762` |
| **Malignant F1-Score (`pos_label=0`)** | `0.9762` |

### Confusion Matrix (`n = 114`)

| | Predicted Malignant (`0`) | Predicted Benign (`1`) |
|---|---:|---:|
| **True Malignant (`0`)** | `41` | `1` |
| **True Benign (`1`)** | `1` | `71` |

- **Malignant cases incorrectly predicted as benign (False Negatives):** `1`
- **Benign cases incorrectly predicted as malignant (False Positives):** `1`

## Error Analysis: False Negatives vs. False Positives

- **False Negative — Dataset index `73` (`True: 0 malignant`, `Pred: 1 benign`):**
  - Predicted probabilities: `P(malignant=0) = 0.0913`, `P(benign=1) = 0.9087`.
  - Feature values did not show the large tumor radius, perimeter, or concavity extremes typical of malignant cases (largest deviations from training means: `texture error = 0.6205`, `z = -1.05`; `worst fractal dimension = 0.103`, `z = +1.04`; `symmetry error = 0.0122`, `z = -0.98`).
  - **Clinical impact:** A false negative is the highest-risk error in cancer screening because a malignancy could be missed or delayed.
- **False Positive — Dataset index `541` (`True: 1 benign`, `Pred: 0 malignant`):**
  - Predicted probabilities: `P(malignant=0) = 0.6341`, `P(benign=1) = 0.3659`.
  - Elevated `mean texture = 24.99` (`z = +1.30`), `compactness error = 0.0465` (`z = +1.14`), and `worst compactness = 0.4202` (`z = +1.04`) pushed this borderline benign tumor across the `0.50` threshold.
  - **Clinical impact:** A false positive triggers unnecessary follow-up imaging/biopsy and patient anxiety, but is less severe than missing a malignant tumor. Adjusting the decision threshold can further reduce false negatives at the expense of higher false positives.

## Limitations & Responsible-Use Disclaimer

- **Dataset Size & Scope:** The dataset contains `569` samples from a single historical cohort (fine-needle aspirate digitized images from Wisconsin) and may not generalize across different imaging protocols, equipment, or patient demographics.
- **Static Threshold (`0.50`):** Predictions use scikit-learn's default `0.50` probability cutoff; clinical deployment would require domain-specific threshold calibration and probability calibration checks.
- **Disclaimer:** This project is for **educational and technical assessment purposes only**. It is **not** a certified medical device and must **not** be used for clinical diagnosis or patient treatment decisions.

## AI Assistance Disclosure

Antigravity and ChatGPT were used as AI-assisted tools during project development for coding support, debugging, implementation guidance, and documentation review. The project code and execution results were reviewed and verified before submission. Model selection, evaluation results, and project decisions are documented based on actual execution.