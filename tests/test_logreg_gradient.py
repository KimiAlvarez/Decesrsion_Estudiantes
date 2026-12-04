"""Pruebas de la regresión logística con descenso de gradiente (src/logreg_gradient.py)."""
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.logreg_gradient import LogisticRegressionGD


def _datos(n=600, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X @ np.array([1.5, -2.0, 0.5, 0.0]) + rng.normal(size=n) > 0).astype(int)
    return X, y


def test_gradient_descent_matches_sklearn_optimum():
    """Con la misma función de costo (entropía cruzada + L2 con C=1) deben coincidir los pesos."""
    X, y = _datos()
    gd = LogisticRegressionGD().fit(X, y)
    ref = LogisticRegression(max_iter=5000, tol=1e-10).fit(X, y)
    assert np.abs(gd.coef_ - ref.coef_[0]).max() < 1e-3
    assert abs(gd.intercept_ - ref.intercept_[0]) < 1e-3
    assert (gd.predict(X) == ref.predict(X)).mean() > 0.99


def test_gradient_descent_reduces_loss_and_returns_valid_probabilities():
    X, y = _datos()
    gd = LogisticRegressionGD().fit(X, y)
    assert gd.loss_history_[-1] < gd.loss_history_[0]
    proba = gd.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert ((proba >= 0) & (proba <= 1)).all()
