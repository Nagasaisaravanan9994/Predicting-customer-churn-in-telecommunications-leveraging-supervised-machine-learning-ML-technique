"""
Customer Churn Prediction in UK Telecoms – Ofcom Switching Tracker 2023

Machine learning project for predicting customer churn in UK telecom services.
Reproduces results using CRISP-DM methodology.

Steps:
1) Data understanding and preparation
2) Modelling (Logistic Regression, Random Forest, XGBoost)
   - Imbalance handling: no treatment, class weighting, SMOTE
3) Evaluation on held-out test set with bootstrap confidence intervals
4) Interpretation with SHAP and logistic-regression coefficients

Data: switching-tracker-2023-respondent-level-data.csv (Ofcom, 2023)
Place this file in the same folder as this script.
"""

import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (recall_score, precision_score, f1_score, roc_auc_score,
                            average_precision_score, accuracy_score, confusion_matrix,
                            roc_curve, precision_recall_curve)
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as IPipe
from imblearn.over_sampling import SMOTE
import shap

SEED = 42


# ============================================================================
# 1. DATA PREPARATION
# ============================================================================

RAW = 'switching-tracker-2023-respondent-level-data.csv'

def load():
    """
    Load and prepare data for modelling.

    Population: decision-makers for mobile (Q3B) or fixed broadband (Q3C).
    Target: switched mobile or broadband provider in the last 12 months,
            excluding switches made when moving home (Ofcom summary variables ANYSWITCHB, ANYSWITCHC).
    Predictors: demographics, services held, bundling (Q9), deal-watching (Q34),
                confidence (Q36) and attitudes (Q37).

    Excluded to avoid leakage/temporal ambiguity:
    - switching-history questions (Q28–Q29)
    - contract status and tenure
    - satisfaction with the current provider (Q20)
    - recent search behaviour (Q21, Q23, Q27)
    """
    d = pd.read_csv(RAW, low_memory=False)

    # Population: decision makers for mobile or fixed broadband
    d = d[(d.Q3B == 1) | (d.Q3C == 1)].copy()

    # Target: switched mobile/broadband provider in last 12m, excluding moves
    y = ((d.ANYSWITCHB == 1) | (d.ANYSWITCHC == 1)).astype(int)

    X = pd.DataFrame(index=d.index)

    # Demographics
    X['age_band'] = d.S4.where(d.S4.between(1, 7))  # 1=<25 ... 7=75+
    X['gender_woman'] = (d.S5 == 2).astype(int)
    X['seg'] = np.select([d.QS6A == 1, d.QS6B == 1, d.QS6C == 1, d.QS6D == 1],
                         [4, 3, 2, 1], np.nan)  # AB=4 ... DE=1
    X['employed'] = (d.QS7I == 1).astype(int)
    X['retired'] = (d.QS7F == 1).astype(int)
    X['student'] = (d.QS7D == 1).astype(int)
    X['income_band'] = d.C6.where(d.C6.between(1, 7))
    edu = d.C6A
    X['degree'] = edu.isin([10, 11, 12]).astype(int)
    X['household_size'] = pd.to_numeric(d.C3, errors='coerce')
    X['nation_england'] = (d.S1 == 1).astype(int)

    # Services and bundling (mooring)
    X['has_landline'] = d.Q1A
    X['has_broadband'] = d.Q1C
    X['has_tv'] = d.Q1D
    X['dm_mobile'] = d.Q3B
    X['dm_broadband'] = d.Q3C
    X['regards_bundle'] = (d.Q9ABP == 0).astype(int)

    # Deal-search engagement (Q34) and confidence (Q36)
    X['deal_watching'] = np.select([d.Q34A == 1, d.Q34B == 1, d.Q34C == 1, d.Q34E == 1],
                                   [3, 2, 1, 0], np.nan)
    X['conf_compare_costs'] = d.Q36AF
    X['conf_talk_provider'] = d.Q36BF
    X['conf_terminology'] = d.Q36CF
    X['conf_options'] = d.Q36DF

    # Attitudes (Q37): 1 = agree
    att = {
        'Q37_01': 'trust_comparison_sites',
        'Q37_02': 'providers_overcharge',
        'Q37_03': 'comfortable_costs',
        'Q37_04': 'no_difference_providers',
        'Q37_05': 'loyal_to_provider',
        'Q37_06': 'worry_things_go_wrong',
        'Q37_07': 'prepared_spend_time',
        'Q37_08': 'suspicious_cheap_deal',
        'Q37_09': 'bundle_better_deal',
        'Q37_10': 'bundle_complicates_search',
        'Q37_12': 'fear_loss_of_service'
    }

    for k, v in att.items():
        X[v] = (d[k] == 1).astype(int)

    return X.astype(float), y, d.WT1


# Push-Pull-Mooring framework
PPM = {
    'push': ['providers_overcharge', 'no_difference_providers'],
    'pull': ['trust_comparison_sites', 'bundle_better_deal'],
    'mooring': [
        'loyal_to_provider', 'worry_things_go_wrong', 'fear_loss_of_service',
        'bundle_complicates_search', 'regards_bundle', 'suspicious_cheap_deal',
        'prepared_spend_time', 'deal_watching', 'conf_compare_costs',
        'conf_talk_provider', 'conf_terminology', 'conf_options', 'comfortable_costs'
    ]
}

# Load data
X, y, w = load()
print('Respondents:', len(y), '| switchers:', int(y.sum()),
      f'| unweighted rate: {y.mean():.3f}',
      f'| weighted rate: {(y*w).sum()/w.sum():.3f}')
print('Missing values:')
print(X.isna().sum()[X.isna().sum() > 0])

# Verification: class balance and descriptive switching rates
print("\nSwitching rates by feature:")
for f in ['prepared_spend_time', 'loyal_to_provider', 'worry_things_go_wrong',
          'trust_comparison_sites', 'regards_bundle']:
    print(f'{f:28s} agree/yes: {y[X[f]==1].mean():.3f} | '
          f'disagree/no: {y[X[f]==0].mean():.3f}')

print("\nSwitching rates by deal_watching engagement:")
print(y.groupby(X.deal_watching).mean().round(3))


# ============================================================================
# 2. TRAIN/TEST SPLIT AND MODELLING
# ============================================================================

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f'\nTrain: {len(ytr)} ({int(ytr.sum())} switchers) | '
      f'Test: {len(yte)} ({int(yte.sum())} switchers)')

spw = (1 - ytr.mean()) / ytr.mean()


def make(model, strategy):
    """
    Build a pipeline with preprocessing and a classifier.

    Stratified 80/20 split. Imputation, scaling and SMOTE sit inside the pipeline,
    so they are fitted only on training folds (no leakage).
    Hyperparameters are tuned by 5-fold stratified grid search using PR-AUC.
    """
    steps = [
        ('imp', SimpleImputer(strategy='median', add_indicator=True)),
        ('sc', StandardScaler())
    ]

    if strategy == 'smote':
        steps.append(('smote', SMOTE(random_state=SEED)))

    if model == 'LR':
        clf = LogisticRegression(
            max_iter=2000,
            class_weight='balanced' if strategy == 'weight' else None,
            random_state=SEED
        )
        grid = {'clf__C': [0.01, 0.1, 1, 10]}
    elif model == 'RF':
        clf = RandomForestClassifier(
            n_estimators=500,
            class_weight='balanced' if strategy == 'weight' else None,
            random_state=SEED,
            n_jobs=-1
        )
        grid = {
            'clf__max_depth': [4, 8, None],
            'clf__min_samples_leaf': [1, 5, 20]
        }
    else:  # XGB
        clf = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            eval_metric='logloss',
            random_state=SEED,
            n_jobs=4,
            scale_pos_weight=spw if strategy == 'weight' else 1
        )
        grid = {
            'clf__max_depth': [2, 3, 5],
            'clf__subsample': [0.8, 1.0]
        }

    steps.append(('clf', clf))
    return IPipe(steps), grid


# Train and evaluate models
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows, fitted = [], {}

print("\nTraining models...")
for m in ['LR', 'RF', 'XGB']:
    for s in ['none', 'weight', 'smote']:
        pipe, grid = make(m, s)
        gs = GridSearchCV(pipe, grid, scoring='average_precision', cv=cv).fit(Xtr, ytr)
        best = gs.best_estimator_
        fitted[(m, s)] = best

        cvr = cross_validate(best, Xtr, ytr, cv=cv,
                           scoring={'pr': 'average_precision', 'roc': 'roc_auc'})

        p = best.predict_proba(Xte)[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()

        rows.append(dict(
            model=m, imbalance=s, best_params=gs.best_params_,
            cv_pr_auc=cvr['test_pr'].mean(), cv_pr_sd=cvr['test_pr'].std(),
            cv_roc_auc=cvr['test_roc'].mean(),
            accuracy=accuracy_score(yte, pred),
            precision=precision_score(yte, pred, zero_division=0),
            recall=recall_score(yte, pred), f1=f1_score(yte, pred),
            roc_auc=roc_auc_score(yte, p),
            pr_auc=average_precision_score(yte, p),
            TP=tp, FP=fp, FN=fn, TN=tn
        ))

results = pd.DataFrame(rows)
print("\nModel Results:")
print(results.round(3))


# ============================================================================
# 3. EVALUATION: BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================================

print("\nBootstrap confidence intervals (1,000 resamples of test set):")
rng = np.random.default_rng(SEED)
ci = []

for m in ['LR', 'RF', 'XGB']:
    p = fitted[(m, 'weight')].predict_proba(Xte)[:, 1]
    r, a = [], []

    for _ in range(1000):
        i = rng.integers(0, len(yte), len(yte))
        yy = yte.values[i]
        r.append(roc_auc_score(yy, p[i]))
        a.append(average_precision_score(yy, p[i]))

    ci.append([m, *np.percentile(r, [2.5, 97.5]), *np.percentile(a, [2.5, 97.5])])

ci_df = pd.DataFrame(ci, columns=['model', 'ROC_lo', 'ROC_hi', 'PR_lo', 'PR_hi'])
print(ci_df.round(3))


# ============================================================================
# 4. ROC AND PRECISION-RECALL CURVES
# ============================================================================

fig, ax = plt.subplots(1, 2, figsize=(10, 4))

for m in ['LR', 'RF', 'XGB']:
    p = fitted[(m, 'weight')].predict_proba(Xte)[:, 1]

    # ROC curve
    f, t, _ = roc_curve(yte, p)
    ax[0].plot(f, t, label=f'{m} (AUC={roc_auc_score(yte, p):.2f})')

    # Precision-recall curve
    pr, rc, _ = precision_recall_curve(yte, p)
    ax[1].plot(rc, pr, label=f'{m} (AP={average_precision_score(yte, p):.2f})')

ax[0].plot([0, 1], [0, 1], 'k--')
ax[1].axhline(yte.mean(), ls='--', c='k', label='No skill')
ax[0].set_title('ROC')
ax[1].set_title('Precision–Recall')
ax[0].legend()
ax[1].legend()
plt.show()


# ============================================================================
# 5. INTERPRETATION: SHAP AND LOGISTIC REGRESSION
# ============================================================================

print("\nInterpretation: SHAP (Random Forest, class-weighted)...")

# SHAP analysis
pipe = fitted[('RF', 'weight')]
Xt = pipe[:-1].transform(Xte)
names = list(pipe.named_steps['imp'].get_feature_names_out(Xte.columns))

sv = shap.TreeExplainer(pipe[-1]).shap_values(Xt)
sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv[1]

imp = pd.DataFrame({
    'feature': names,
    'mean_abs_shap': np.abs(sv).mean(0)
}).sort_values('mean_abs_shap', ascending=False)

print("\nTop 12 features by SHAP importance:")
print(imp.head(12))

shap.summary_plot(sv, Xt, feature_names=names, max_display=12)


# Logistic Regression interpretation
print("\nInterpretation: Logistic Regression (class-weighted)...")

lr = fitted[('LR', 'weight')]
coef = pd.DataFrame({
    'feature': list(lr.named_steps['imp'].get_feature_names_out(Xte.columns)),
    'coef': lr[-1].coef_[0]
})
coef['odds_ratio_per_SD'] = np.exp(coef.coef)

print("\nTop 12 features by absolute coefficient:")
print(coef.reindex(coef.coef.abs().sort_values(ascending=False).index).head(12).round(3))


# ============================================================================
# NOTES
# ============================================================================
"""
- Survey weights (WT1) are used only to report the weighted switching rate;
  models are trained unweighted.
- Results may vary very slightly across library versions; fixed seeds are used throughout.
"""
