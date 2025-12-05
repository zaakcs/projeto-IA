import os
import json
import joblib
import pandas as pd

from preprocess import load_data, preprocess
from models import get_models, get_param_grids
from evaluation import evaluate_cv

from sklearn.model_selection import GridSearchCV

DATA_PATH = os.path.join('data', 'winequality-red.csv')
RESULTS_DIR = 'results'

def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    ensure_dirs()

    print('Loading data...')
    df = load_data(DATA_PATH)

    print('Preprocessing...')
    X, y, scaler = preprocess(df)

    joblib.dump(scaler, os.path.join(RESULTS_DIR, 'scaler.joblib'))

    models = get_models()
    grids = get_param_grids()

    metrics_rows = []
    best_params = {}

    for name, model in models.items():
        print(f'\nTraining {name}...')
        param_grid = grids.get(name, {})

        if param_grid:
            gs = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
            gs.fit(X, y)
            best = gs.best_estimator_
            best_params[name] = gs.best_params_
            print(f' Best params: {gs.best_params_}')
        else:
            model.fit(X, y)
            best = model

        # Evaluate with 10-fold stratified CV
        summary, raw = evaluate_cv(best, X, y, cv_splits=10)

        metrics_rows.append({
            'model': name,
            'accuracy_mean': summary['accuracy_mean'],
            'accuracy_std': summary['accuracy_std'],
            'precision_mean': summary['precision_mean'],
            'precision_std': summary['precision_std'],
            'recall_mean': summary['recall_mean'],
            'recall_std': summary['recall_std'],
            'f1_mean': summary['f1_mean'],
            'f1_std': summary['f1_std']
        })

        # save the trained best model
        joblib.dump(best, os.path.join(RESULTS_DIR, f'{name}_best.joblib'))

    # save results
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'metrics.csv'), index=False)

    with open(os.path.join(RESULTS_DIR, 'best_params.json'), 'w') as f:
        json.dump(best_params, f, indent=2)

    print('\nAll done. Results saved in results/')

if __name__ == '__main__':
    main()
