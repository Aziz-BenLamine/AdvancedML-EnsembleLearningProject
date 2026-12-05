"""Build the four model pipelines used in the comparison.

Stacking combines predictions from Random Forest and Gradient Boosting with a
Logistic Regression final model. Logistic Regression is also kept separately
as the simple baseline.
"""

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import CV_FOLDS, RANDOM_STATE
from .preprocessing import make_preprocessor


def make_model_pipeline(X, model):
    """Put preprocessing and a classifier in one leak-free pipeline."""
    return Pipeline([("preprocess", make_preprocessor(X)), ("model", model)])


def build_models(X):
    """Return simple named pipelines. Every model supports probabilities."""
    logistic = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    random_forest = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    gradient_boosting = GradientBoostingClassifier(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=2,
        random_state=RANDOM_STATE,
    )
    stacking = StackingClassifier(
        estimators=[("forest", random_forest), ("boosting", gradient_boosting)],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=CV_FOLDS,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    return {
        "logistic": make_model_pipeline(X, logistic),
        "random_forest": make_model_pipeline(X, random_forest),
        "gradient_boosting": make_model_pipeline(X, gradient_boosting),
        "stacking": make_model_pipeline(X, stacking),
    }


def parameter_grids():
    """Small settings to try; ``model__`` points inside the outer pipeline."""
    return {
        "logistic": {"model__C": [0.5, 1.0]},
        "random_forest": {"model__max_depth": [None, 8]},
        "gradient_boosting": {"model__max_depth": [1, 2]},
        "stacking": {"model__final_estimator__C": [0.5, 1.0]},
    }
