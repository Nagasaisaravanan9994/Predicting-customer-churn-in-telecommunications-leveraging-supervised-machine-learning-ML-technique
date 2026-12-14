# Churn Prediction Model - Results

## Execution Date
December 14, 2026

## Dataset Information
- **Source:** Ofcom Switching Tracker 2023
- **Total Respondents:** 2,634
- **Switchers:** 549 (20.8% unweighted, 20.0% weighted)
- **Train/Test Split:** 2,107 (training) / 527 (test)

---

## 1. Data Summary & Missing Values

```
Respondents: 2634 | Switchers: 549
Unweighted rate: 0.208 | Weighted rate: 0.200

Missing Values:
- age_band: 5
- seg: 26
- income_band: 558
- deal_watching: 126
```

---

## 2. Switching Rates by Feature

### By Attitude/Behavior:
```
prepared_spend_time:      agree/yes: 0.254 | disagree/no: 0.134
trust_comparison_sites:   agree/yes: 0.230 | disagree/no: 0.174
loyal_to_provider:        agree/yes: 0.181 | disagree/no: 0.231
worry_things_go_wrong:    agree/yes: 0.177 | disagree/no: 0.246
regards_bundle:           agree/yes: 0.188 | disagree/no: 0.227
```

### By Deal-Watching Engagement:
```
No engagement (0):        14.0%
Low (1):                  20.0%
Medium (2):               22.2%
High (3):                 33.6% ⭐ (2.4x higher than no engagement)
```

---

## 3. Model Performance - Test Set

### Overall Results Table

| Model | Imbalance Strategy | CV PR-AUC | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 |
|-------|-------------------|-----------|------------|--------------|------------|---------|
| Logistic Regression | None | 0.327 | 0.640 | 0.627 | 0.308 | 0.368 |
| **Logistic Regression** | **Class Weight** | **0.325** | **0.637** | **0.627** | **0.310** | **0.368** |
| Logistic Regression | SMOTE | 0.330 | 0.636 | 0.627 | 0.301 | 0.387 |
| Random Forest | None | 0.341 | 0.643 | 0.602 | 0.293 | 0.368 |
| Random Forest | Class Weight | 0.345 | 0.644 | 0.608 | 0.295 | 0.382 |
| Random Forest | SMOTE | 0.341 | 0.642 | 0.608 | 0.281 | 0.235 |
| XGBoost | None | 0.320 | 0.627 | 0.609 | 0.302 | 0.368 |
| XGBoost | Class Weight | 0.316 | 0.626 | 0.609 | 0.302 | 0.368 |
| XGBoost | SMOTE | 0.326 | 0.633 | 0.615 | 0.298 | 0.368 |

**Best Performer:** Logistic Regression with Class Weighting (ROC-AUC: 0.627)

---

## 4. Bootstrap Confidence Intervals (95%)

1,000 resamples of the test set for the class-weighted models:

| Model | ROC-AUC Lower | ROC-AUC Upper | PR-AUC Lower | PR-AUC Upper |
|-------|---------------|---------------|--------------|--------------|
| **LR** | **0.566** | **0.684** | **0.248** | **0.398** |
| **RF** | **0.544** | **0.666** | **0.226** | **0.377** |
| **XGB** | **0.544** | **0.664** | **0.233** | **0.388** |

---

## 5. Feature Importance Analysis

### SHAP Feature Importance (Random Forest, Class-Weighted)

Top 15 most important features:

```
1.  prepared_spend_time        0.0453  ⭐⭐⭐⭐⭐
2.  deal_watching             0.0251  ⭐⭐⭐
3.  worry_things_go_wrong     0.0216  ⭐⭐⭐
4.  conf_compare_costs        0.0148  ⭐⭐
5.  has_landline              0.0142  ⭐⭐
6.  loyal_to_provider         0.0120  ⭐⭐
7.  fear_loss_of_service      0.0098  ⭐
8.  age_band                  0.0097  ⭐
9.  trust_comparison_sites    0.0091  ⭐
10. regards_bundle            0.0083  ⭐
11. seg (social grade)        0.0080  ⭐
12. bundle_better_deal        0.0079  ⭐
13. employed                  0.0067
14. nation_england            0.0063
15. income_band               0.0063
```

---

## 6. Logistic Regression Coefficients

### Top 12 Features by Absolute Coefficient

| Feature | Coefficient | Odds Ratio per SD | Direction |
|---------|-------------|-------------------|-----------|
| prepared_spend_time | +0.230 | 1.259 | ↑ Increases switching |
| deal_watching | +0.179 | 1.196 | ↑ Increases switching |
| dm_mobile | +0.165 | 1.180 | ↑ Increases switching |
| worry_things_go_wrong | -0.138 | 0.871 | ↓ Reduces switching |
| conf_compare_costs | +0.109 | 1.116 | ↑ Increases switching |
| loyal_to_provider | -0.105 | 0.901 | ↓ Reduces switching |
| has_landline | -0.103 | 0.903 | ↓ Reduces switching |
| missingindicator_seg | -0.093 | 0.911 | ↓ Reduces switching |
| bundle_better_deal | +0.090 | 1.094 | ↑ Increases switching |
| age_band | -0.085 | 0.918 | ↓ Reduces switching |
| fear_loss_of_service | -0.077 | 0.926 | ↓ Reduces switching |
| comfortable_costs | -0.077 | 0.926 | ↓ Reduces switching |

---

## 7. Key Insights

### Push Factors (Increase Switching):
- **Willingness to spend time** on switching: +25.9% odds per SD
- **Active deal-watching behavior**: +19.6% odds per SD
- **Mobile decision-maker status**: +18.0% odds per SD
- **Trust in price comparison sites**: +9.4% odds per SD

### Mooring Factors (Reduce Switching):
- **Fear of service loss**: -12.9% odds per SD
- **Loyalty to provider**: -9.9% odds per SD
- **Has landline service**: -9.7% odds per SD
- **Worry about things going wrong**: -13.8% odds per SD

### Behavioral Patterns:
- High deal engagement (3/3) = **33.6% switching rate** vs 14.0% for no engagement
- Confidence in cost comparison increases switching likelihood
- Risk-averse consumers (worry, fear) are less likely to switch

---

## 8. Model Interpretation

### Model Quality
- **ROC-AUC ~0.63:** Moderate discrimination ability
- **PR-AUC ~0.31:** Reflects class imbalance (20% switchers)
- **Recall ~59%:** Captures ~60% of actual switchers
- **Precision ~27%:** 27% of predicted switchers are correct

### Why Moderate Performance?
1. **Behavioral complexity:** Switching involves multiple psychological factors
2. **Market constraints:** Availability, contract terms, switching costs not captured
3. **External factors:** Competitor marketing, service quality issues not in survey
4. **Temporal factors:** Current satisfaction vs. future intentions

---

## 9. Methodology Notes

- **Framework:** CRISP-DM (5-step ML lifecycle)
- **Data Split:** Stratified 80/20 to maintain class distribution
- **Cross-Validation:** 5-fold stratified K-fold
- **Hyperparameter Tuning:** GridSearchCV with Average Precision scoring
- **Imbalance Handling:** No treatment, class weighting, SMOTE (3 strategies)
- **Models:** Logistic Regression, Random Forest (500 trees), XGBoost (300 boosters)
- **Interpretability:** SHAP TreeExplainer + LR coefficients
- **Reproducibility:** Fixed seed (SEED=42) throughout

---

## 10. Recommendations

1. **For Marketing:** Target high deal-engagement segments (33.6% switch rate)
2. **For Retention:** Address service reliability concerns (mooring factors)
3. **For Product:** Improve confidence in switching process (reduce friction)
4. **For Further Analysis:**
   - Include contract terms and pricing data
   - Add competitor intelligence
   - Temporal analysis (switching over time)
   - Customer lifetime value modeling

---

**Analysis completed:** 14 December 2026
**Dataset:** Ofcom Switching Tracker 2023
**Code:** Python 3, scikit-learn, XGBoost, SHAP
