# Tele Customer Churn Prediction

This project predicts telecom customer churn and compares multiple classification models using the Telco Customer Churn dataset. It is designed as a practical retention-analytics workflow: identify likely churners, quantify model trade-offs, and highlight the strongest predictive drivers.

## Business Storyline

Telecom churn is costly: when a customer leaves, acquisition costs increase and recurring revenue drops. The core question in this project is:

"Given a customer's service profile, contract type, billing behavior, and tenure, can we detect churn risk early enough to intervene?"

This repository answers that question by building a full modeling pipeline and benchmarking 3 algorithms on the same train/test split.

## Dataset and Scope

- Dataset: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Original rows: 7043
- Rows after cleaning: 7032
- Removed during cleaning: 11 rows (invalid/blank `TotalCharges` after numeric conversion)
- Target: `Churn` (1 = churn, 0 = retained)

## What the Pipeline Does

1. Loads and inspects raw customer data.
2. Drops non-predictive identifier (`customerID`).
3. Converts `TotalCharges` to numeric and removes invalid rows.
4. Encodes categorical variables:
	 - Binary mapping for columns such as `Partner`, `Dependents`, and `PaperlessBilling`
	 - One-hot encoding for multi-class service and payment columns
5. Splits data into train/test sets (80/20, `random_state=42`).
6. Scales features with `StandardScaler`.
7. Trains and evaluates:
	 - Logistic Regression
	 - Random Forest
	 - Support Vector Machine (linear kernel)
8. Exports top feature importances from Random Forest to `feature_importance_plot.png`.

## Numerical Results (From Current Run)

Test set size: 1407 customers

| Model | Accuracy | Precision (Churn) | Recall (Churn) | F1 (Churn) |
|------|----------|-------------------|----------------|------------|
| Logistic Regression | 0.7875 | 0.6206 | 0.5160 | 0.5600 |
| Random Forest | 0.7868 | 0.6360 | 0.4626 | 0.5400 |
| SVM (Linear) | **0.7953** | **0.6361** | **0.5374** | **0.5800** |

### Confusion Matrices

- Logistic Regression: `[[915, 118], [181, 193]]`
- Random Forest: `[[934, 99], [201, 173]]`
- SVM (Linear): `[[918, 115], [173, 201]]`

## Model Comparison and Interpretation

- SVM (Linear) is the strongest overall in this run.
	- Best accuracy (0.7953)
	- Best churn recall (0.5374), meaning it detects more true churners than the other two models
	- Best churn F1 (0.58), giving the strongest precision-recall balance
- Random Forest is the most conservative for churn detection.
	- It has competitive precision (0.6360) but the lowest recall (0.4626), so it misses more churners
- Logistic Regression is stable and interpretable.
	- Slightly lower than SVM but still balanced and reliable as a baseline

If retention campaigns prioritize catching as many churners as possible, SVM is the best candidate from this benchmark.

## Project Structure

```text
.
|-- Tele_customer_churn.py
|-- WA_Fn-UseC_-Telco-Customer-Churn.csv
|-- feature_importance_plot.png
|-- README.md
|-- LICENSE
```

## Environment Setup

Install Python 3.9+ and dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Run the Project

```bash
python Tele_customer_churn.py
```

Expected outputs:

- Console metrics for all models
- Classification reports and confusion matrices
- Saved chart: `feature_importance_plot.png`

## Notes for Improvement

- Add cross-validation to reduce single-split variance.
- Tune hyperparameters (`C`, `gamma`, tree depth, etc.) for fairer model optimization.
- Add ROC-AUC and PR-AUC for deeper churn-risk evaluation under class imbalance.
- Persist trained pipeline (encoder + scaler + model) for production scoring.

## License

This project is licensed under the terms in the `LICENSE` file.
