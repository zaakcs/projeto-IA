import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    """Carrega o CSV do Wine Quality (red)."""
    df = pd.read_csv(path, sep=';')
    return df

def preprocess(df, target_col='quality'):
    """Limpeza básica e separação X, y. Normaliza atributos numéricos."""
    df = df.copy()
    df = df.dropna()

    X = df.drop(columns=[target_col])
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler
