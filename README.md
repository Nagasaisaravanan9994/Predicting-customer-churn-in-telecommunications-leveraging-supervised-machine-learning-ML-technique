# Customer Churn Prediction in UK Telecoms – Ofcom Switching Tracker 2023

This repository contains a reproducible machine learning project that predicts customer churn in UK telecom switching using the Ofcom Switching Tracker 2023 dataset.

## Project Overview

The project follows the **CRISP-DM methodology** with four main steps:

1. **Data Understanding & Preparation** - Feature engineering from Ofcom survey data
2. **Modelling** - Logistic Regression, Random Forest, and XGBoost with imbalance handling (no treatment, class weighting, SMOTE)
3. **Evaluation** - Test set performance with bootstrap confidence intervals
4. **Interpretation** - SHAP analysis and logistic regression coefficients

## Dataset

**Data Source:** Ofcom Switching Tracker 2023 (respondent-level)

**File:** `switching-tracker-2023-respondent-level-data.csv`

Place this file in the same directory as the script before running.

**Population:** Decision-makers for mobile or fixed broadband services

**Target Variable:** Switched provider in the last 12 months (excluding moves)

**Predictors:** 
- Demographics (age, gender, socioeconomic segment, employment, education, income, household size)
- Services held (landline, broadband, TV, bundling)
- Deal-searching engagement
- Confidence in switching (cost comparison, provider communication, terminology, available options)
- Attitudes toward switching (trust, provider overcharging, loyalty, risk perception, bundling)

## Installation

### Requirements

- Python 3.8+
- pip

### Setup

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place the Ofcom dataset in the same directory:
   - `switching-tracker-2023-respondent-level-data.csv`

## Usage

Run the script:

```bash
python churn_prediction_ofcom_2023.py
```

The script will:
1. Load and prepare the data
2. Train 9 models (3 algorithms × 3 imbalance strategies)
3. Display results on the test set
4. Calculate bootstrap confidence intervals
5. Plot ROC and Precision-Recall curves
6. Explain predictions using SHAP and logistic regression coefficients

## Model Performance

The script trains and compares:

| Model | Strategies |
|-------|-----------|
| **Logistic Regression** | None, Class Weighting, SMOTE |
| **Random Forest** | None, Class Weighting, SMOTE |
| **XGBoost** | None, Class Weighting, SMOTE |

Performance is evaluated using:
- ROC-AUC
- PR-AUC (Average Precision)
- F1 Score
- Precision & Recall

## Key Findings

The models identify the following as predictive factors for switching:

**Push Factors (increase switching):**
- Perceived provider overcharging
- Belief that providers are not differentiated

**Pull Factors (increase switching):**
- Trust in price comparison sites
- Belief that bundling offers better deals

**Mooring Factors (reduce switching):**
- Loyalty to current provider
- Fear of service loss
- Concerns about bundling complexity
- Lack of confidence in cost comparison or provider communication

## Reproducibility

- Fixed random seed (SEED = 42) throughout
- Stratified train/test split (80/20)
- 5-fold stratified cross-validation
- Hyperparameter tuning via GridSearchCV (scoring: Average Precision)

**Note:** Results may vary slightly across scikit-learn library versions.

## License

This project reproduces results from an academic research project. Please refer to the original research paper for citation and licensing information.

## References

- Ofcom (2023). Switching Tracker 2023. Available at: [Ofcom website]
- Dataset includes respondent-level survey responses from N=2,634 decision-makers

## Author

This project is based on CRISP-DM methodology for machine learning model development and deployment.
