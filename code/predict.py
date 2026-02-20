"""
predict.py  —  Project Retention: Inference Module
===================================================
Loads serialised artifacts and scores new customer records.

Changes vs original
--------------------
BUG   open() with no error handling → now raises FileNotFoundError with a
      clear "run main.py first" message instead of a raw Python traceback.
BUG   No input validation → validate_input() now checks for missing / extra
      columns before transformation, raising ValueError with clear guidance.
"""

import pandas as pd
import pickle
from pathlib import Path


# Must match the raw (pre-encoding) features expected by the training pipeline
EXPECTED_COLUMNS = [
    'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure',
    'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
]

CONTINUOUS_COLS = [
    'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary',
]


def _load_artifacts(model_path: Path):
    """
    Load (model, encoders, scaler) tuple from disk.

    FIX: original had no error handling — crashed with a raw FileNotFoundError
    if the model had not been trained yet.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at: {model_path}\n"
            "Train the model first by running:  python code/main.py"
        )
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def validate_input(X: pd.DataFrame) -> None:
    """
    Check that X contains exactly the expected raw feature columns.

    FIX: original had no validation — missing or extra columns silently
    produced wrong predictions or cryptic downstream errors.
    """
    missing = set(EXPECTED_COLUMNS) - set(X.columns)
    extra   = set(X.columns) - set(EXPECTED_COLUMNS)
    if missing:
        raise ValueError(
            f"Input is missing required columns: {sorted(missing)}"
        )
    if extra:
        raise ValueError(
            f"Input contains unexpected columns (remove them): {sorted(extra)}"
        )


def predict(X_input: pd.DataFrame):
    """
    Score one or more customer records.

    Parameters
    ----------
    X_input : pd.DataFrame
        Raw (un-encoded, un-scaled) customer features.

    Returns
    -------
    predictions   : np.ndarray  shape (n,)    — binary label (1 = churn)
    probabilities : np.ndarray  shape (n, 2)  — [:, 1] is the churn probability
    """
    base_path  = Path(__file__).parent.parent
    model_path = base_path / 'model' / 'model.pickle'

    model, encoders, scaler = _load_artifacts(model_path)

    validate_input(X_input)

    X = X_input.copy()

    # Apply saved encoders
    for column, encoder in encoders.items():
        encoded = pd.DataFrame(
            encoder.transform(X[[column]]),
            columns=encoder.get_feature_names_out([column]),
            index=X.index,
        )
        X = pd.concat([X.drop(column, axis=1), encoded], axis=1)

    # Apply saved scaler
    X[CONTINUOUS_COLS] = scaler.transform(X[CONTINUOUS_COLS])

    return model.predict(X), model.predict_proba(X)
