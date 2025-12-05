from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def get_models():
    """Retorna um dicionário com estimadores não ajustados."""
    models = {
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'KNN': KNeighborsClassifier(),
        'NaiveBayes': GaussianNB(),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'MLP': MLPClassifier(max_iter=500, random_state=42)
    }
    return models


def get_param_grids():
    """Parâmetros para GridSearch conforme o PDF do projeto."""
    grids = {
        'DecisionTree': {
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 5, 10]
        },
        'KNN': {
            'n_neighbors': [3, 5, 7],
            'weights': ['uniform', 'distance']
        },
        'NaiveBayes': {
            'var_smoothing': [1e-9, 1e-8, 1e-7]
        },
        'LogisticRegression': {
            'C': [0.1, 1, 10],
            'solver': ['lbfgs', 'liblinear']
        },
        'MLP': {
            'hidden_layer_sizes': [(50,), (50, 50)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001]
        }
    }
    return grids
