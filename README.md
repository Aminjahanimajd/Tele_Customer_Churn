# Telecom Customer Churn Prediction

This project predicts customer churn using the Telco Customer Churn dataset. It demonstrates data cleaning, feature engineering, model training (Logistic Regression, Random Forest, SVM), evaluation, and visualization of feature importance.

## Files

- `Tele_customer_churn.py` — main script for preprocessing, training and evaluation
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — dataset (original Kaggle file)
- `feature_importance_plot.png` — visualization of top predictive features

## Requirements

- Python 3.7+
- pandas, numpy, scikit-learn, seaborn, matplotlib

Install with:

```
pip install pandas numpy scikit-learn seaborn matplotlib
```

## How to run

1. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate    # Windows (cmd.exe)
   ```

2. Run the analysis script:

   ```bash
   python Tele_customer_churn.py
   ```

3. Review the printed metrics and the generated `feature_importance_plot.png`.

## Summary of findings

- Models used: Logistic Regression, Random Forest, SVM
- Common churn drivers: contract type, tenure, internet service, tech support
- Recommendations: focus retention offers on month‑to‑month customers and improve support services

## Next steps

- Hyperparameter tuning and cross‑validation
- Use SMOTE for class imbalance
- Wrap model in a simple Flask API for online inference

## Author

Mohammadamin (Amin) Jahanimajd — BSc Data Analysis
