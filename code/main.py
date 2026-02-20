"""
main.py  —  Project Retention: XGBoost Churn Prediction Pipeline
================================================================
Trains, evaluates, and serialises the production churn model.

Changes vs original
--------------------
CRITICAL  L68  Data leakage #1 — scaler now fit on X_train only (was full X)
CRITICAL  L69  Data leakage #2 — SMOTE now applied after split, on X_train only (was full X)
CRITICAL  L70  Pipeline order corrected: split → normalise → SMOTE (was normalise → SMOTE → split)
BUG       L73  XGBClassifier() — tuned hyperparameters added, aligned with notebook model
BUG       L29  train_test_split — stratify=y added to preserve 20.4% churn ratio in both splits
BUG       L78  classification_report(y_pred, y_test) — args were SWAPPED, now (y_test, y_pred)
BUG       L82  pickle.dump — model/ dir now auto-created before save (was FileNotFoundError)
QUALITY   L46  SMOTE() — random_state=42 added for full reproducibility
QUALITY        AUC-ROC, per-class recall/precision, confusion matrix, business cost printed
"""

from pathlib import Path
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, recall_score, precision_score)
import xgboost as xgb
from imblearn.over_sampling import SMOTE


# ── Feature definitions ───────────────────────────────────────────────────────

CONTINUOUS_COLS = ['CreditScore', 'Age', 'Tenure', 'Balance',
                   'NumOfProducts', 'EstimatedSalary']
DROP_COLS       = ['RowNumber', 'CustomerId', 'Surname']


# ── Step functions ────────────────────────────────────────────────────────────

def one_hot_encoding(df: pd.DataFrame):
    """Fit one-hot encoders on df, return encoded df + encoder dict."""
    categorical_columns = df.select_dtypes(include='object').columns
    one_hot_encoders = {}

    for column in categorical_columns:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoder.fit(df[[column]])
        encoded = pd.DataFrame(
            encoder.transform(df[[column]]),
            columns=encoder.get_feature_names_out([column]),
            index=df.index,
        )
        df = pd.concat([df.drop(column, axis=1), encoded], axis=1)
        one_hot_encoders[column] = encoder

    return df, one_hot_encoders


def normalise(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Fit MinMaxScaler on X_train, transform both splits.

    FIX: original fit on the full X before split → scaler saw test-set values,
    inflating evaluation metrics (data leakage).
    """
    scaler = MinMaxScaler()
    scaler.fit(X_train[CONTINUOUS_COLS])                         # ← train only
    X_train[CONTINUOUS_COLS] = scaler.transform(X_train[CONTINUOUS_COLS])
    X_test[CONTINUOUS_COLS]  = scaler.transform(X_test[CONTINUOUS_COLS])
    return X_train, X_test, scaler


def oversample(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Apply SMOTE to X_train / y_train only.

    FIX: original applied SMOTE to the full dataset before the split →
    synthetic minority-class rows leaked into the test set, artificially
    inflating recall and F1 scores.
    """
    smote = SMOTE(sampling_strategy='minority', random_state=42)   # ← reproducible
    return smote.fit_resample(X_train, y_train)


def build_model() -> xgb.XGBClassifier:
    """
    Return tuned XGBoost classifier matching the notebook best-practice model.

    FIX: original used XGBClassifier() with all default hyperparameters.
    """
    return xgb.XGBClassifier(
        n_estimators     = 300,
        learning_rate    = 0.05,
        max_depth        = 5,
        min_child_weight = 3,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        eval_metric      = 'logloss',
        random_state     = 42,
        verbosity        = 0,
    )


def evaluate(model, X_test, y_test, X_sm, y_sm) -> None:
    """Print a full business-oriented evaluation report."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    recall    = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    auc       = roc_auc_score(y_test, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    sep = '═' * 60
    print(f'\n{sep}')
    print('  MODEL EVALUATION REPORT')
    print(sep)

    # FIX: original had classification_report(y_pred, y_test) — args swapped.
    print(classification_report(y_test, y_pred,
          target_names=['Retained (0)', 'Churned (1)']))

    print(f'  {"─"*58}')
    print(f'  AUC-ROC              {auc:.4f}   (1.0 = perfect)')
    print(f'  Churn Recall         {recall:.4f}   ← primary business metric')
    print(f'  Churn Precision      {precision:.4f}')
    print(f'  {"─"*58}')
    print(f'  True Positives  (caught churners):    {tp:>5,}')
    print(f'  False Negatives (missed churners):    {fn:>5,}  ← ~€{fn*800:,.0f} LTV at risk')
    print(f'  False Positives (false alarms):       {fp:>5,}  ← ~€{fp*50:,.0f} campaign waste')
    print(f'  True Negatives  (correct retains):    {tn:>5,}')
    print(f'  {"─"*58}')

    # 5-fold stratified CV on the SMOTE-balanced training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_sm, y_sm, cv=cv, scoring='recall')
    print(f'  5-Fold CV Recall (train)  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}')
    print(sep)


# ── Main pipeline ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('Project Retention — Training Pipeline')
    print('=' * 60)

    # 1. Load & clean
    data_path = Path(__file__).parents[1] / 'data' / 'churn_data.csv'
    df = pd.read_csv(data_path)
    print(f'  Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns')

    df.drop(DROP_COLS, axis=1, inplace=True)

    X = df.drop('Exited', axis=1)
    y = df['Exited']
    print(f'  Churn rate: {y.mean()*100:.1f}%  ({y.sum():,} churners / {len(y):,} total)')

    # 2. Encode categorical features on full X (labels not yet touched)
    X, encoders = one_hot_encoding(X)
    print(f'  After encoding: {X.shape[1]} features')

    # 3. ── CORRECT PIPELINE ORDER ──────────────────────────────────────────
    #    split FIRST, then fit all transformers on train only

    # FIX: original did normalise → SMOTE → split (leakage on both steps)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = 0.2,
        random_state = 42,
        stratify     = y,          # FIX: preserves 20.4% churn ratio in both splits
    )
    print(f'  Split — Train: {len(X_train):,}  Test: {len(X_test):,}')

    # 4. Normalise — fit on train only
    X_train, X_test, scaler = normalise(X_train, X_test)
    print('  Normalisation applied (fit on X_train only)')

    # 5. SMOTE — train only
    X_train_sm, y_train_sm = oversample(X_train, y_train)
    ratio = y_train_sm.mean() * 100
    print(f'  SMOTE applied — balanced train: {len(X_train_sm):,} rows  '
          f'({ratio:.0f}% / {100-ratio:.0f}%)')

    # 6. Train
    print('\n  Training XGBoost (tuned hyperparameters)...')
    model = build_model()
    model.fit(X_train_sm, y_train_sm)

    # 7. Evaluate
    evaluate(model, X_test, y_test, X_train_sm, y_train_sm)

    # 8. Save — FIX: auto-create model/ dir before writing
    model_dir = Path(__file__).parents[1] / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / 'model.pickle'
    with open(model_path, 'wb') as f:
        pickle.dump((model, encoders, scaler), f)

    print(f'\n  Saved → {model_path}')
    print('  Run: streamlit run code/bank_churn_app.py')
