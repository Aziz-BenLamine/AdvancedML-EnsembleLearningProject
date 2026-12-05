"""Model explanation helpers.

For stacking, permutation importance is used as a model-agnostic approximation
because the final prediction is produced by several nested estimators.
"""

import pandas as pd
from sklearn.inspection import permutation_importance

from .config import RANDOM_STATE


def patient_factors(model, reference_X, patient_row, n=5):
    """Rank features by how much replacing each with a typical value changes risk.

    This is an approximation for one patient, not a cause-and-effect explanation.
    """
    # Cached Streamlit data may be read-only, so copy before predicting.
    reference_X = reference_X.copy()
    patient_row = patient_row.copy()
    original_probability = float(model.predict_proba(patient_row)[0, 1])
    factors = []

    for feature in reference_X.columns:
        if reference_X[feature].dtype == object:
            common_values = reference_X[feature].dropna().mode()
            typical_value = (
                common_values.iloc[0] if not common_values.empty else "unknown"
            )
        else:
            typical_value = reference_X[feature].median()

        changed_patient = patient_row.copy()
        changed_patient[feature] = typical_value
        changed_probability = float(model.predict_proba(changed_patient)[0, 1])
        factors.append(
            {
                "feature": feature,
                "probability_change": original_probability - changed_probability,
            }
        )

    return (
        pd.DataFrame(factors)
        .sort_values("probability_change", key=abs, ascending=False)
        .head(n)
    )


def top_factors(model, X, y, n=5):
    """Rank features by their effect on AUC when their values are shuffled."""
    # Cached Streamlit data may be read-only; permutation importance shuffles values.
    X = X.copy()
    y = y.copy()
    result = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=3, random_state=RANDOM_STATE
    )
    factors = pd.DataFrame(
        {"feature": X.columns, "importance": result["importances_mean"]}
    )
    return factors.nlargest(n, "importance").reset_index(drop=True)
