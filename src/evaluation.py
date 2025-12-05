import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score

scoring = {
    'accuracy': make_scorer(accuracy_score),
    'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
    'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
    'f1_macro': make_scorer(f1_score, average='macro', zero_division=0)
}

def evaluate_cv(estimator, X, y, cv_splits=10):
    """Executa validação cruzada estratificada com várias métricas."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    res = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False
    )

    summary = {
        'accuracy_mean': np.mean(res['test_accuracy']),
        'accuracy_std': np.std(res['test_accuracy']),
        'precision_mean': np.mean(res['test_precision_macro']),
        'precision_std': np.std(res['test_precision_macro']),
        'recall_mean': np.mean(res['test_recall_macro']),
        'recall_std': np.std(res['test_recall_macro']),
        'f1_mean': np.mean(res['test_f1_macro']),
        'f1_std': np.std(res['test_f1_macro']),
    }

    return summary, res
