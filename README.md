# Tele Customer Churn Prediction

This repository contains an end-to-end machine learning workflow for predicting customer churn in a telecommunications company. The project demonstrates practical data cleaning, feature engineering, model training, and evaluation using a real-world churn dataset.

## Project Overview

Customer churn prediction helps telecom providers identify users at risk of leaving, so retention actions can be taken proactively. In this project, the following steps are implemented:

- Data loading and initial inspection
- Data cleaning and type conversion
- Categorical feature encoding
- Train-test split and feature scaling
- Training multiple classification models
- Performance evaluation using standard classification metrics
- Feature-importance visualization

## Dataset

- File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Target variable: `Churn`
- Domain: Telecommunications customer behavior

The script converts `TotalCharges` to numeric, removes invalid rows, and drops `customerID` before modeling.

## Models Implemented

The project currently trains and evaluates:

- Logistic Regression
- Random Forest Classifier
- Support Vector Machine (SVM)

Model performance is reported with:

- Accuracy
- Precision
- Recall
- Confusion Matrix
- Classification Report

## Project Structure

```text
.
|-- Tele_customer_churn.py
|-- WA_Fn-UseC_-Telco-Customer-Churn.csv
|-- feature_importance_plot.png
|-- README.md
|-- LICENSE
```

## Requirements

Install Python 3.9+ and the following packages:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

You can install dependencies with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## How to Run

1. Clone the repository.
2. Ensure the dataset CSV is in the project root.
3. Run the script:

```bash
python Tele_customer_churn.py
```

The script will print model metrics to the console and save a feature importance figure as `feature_importance_plot.png`.

## Methodology Summary

1. Remove non-informative identifier (`customerID`).
2. Convert `TotalCharges` to numeric and drop resulting null rows.
3. Encode binary and categorical features.
4. Split data into training and test sets.
5. Scale features using `StandardScaler`.
6. Train and compare multiple classifiers.
7. Visualize top features from a Random Forest model.

## Notes

- The current script is written as a single executable pipeline in one file.
- For production or collaboration use, consider refactoring into modular components (data processing, training, evaluation, visualization).

## License

This project is licensed under the terms defined in the `LICENSE` file.
