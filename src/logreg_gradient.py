"""Regresión logística binaria entrenada con descenso de gradiente (solo NumPy).

Es la versión "a mano" de ``sklearn.linear_model.LogisticRegression``: se minimiza la
entropía cruzada (más una penalización L2) actualizando los pesos en dirección contraria
al gradiente, que tiene una forma compacta:

    p = sigmoide(X·w + b)
    ∇w = Xᵀ(p − y)/n + w/(C·n)        ∇b = media(p − y)
    w ← w − lr·∇w                      b ← b − lr·∇b

Con atributos casi colineales (aquí, por ejemplo, ``gpa_momentum = sem2_gpa − sem1_gpa`` o las
columnas *one-hot*) el problema está muy mal condicionado y el descenso de gradiente simple
avanza muy lento por las direcciones "planas". Por eso se usa el gradiente acelerado de Nesterov
(se evalúa el gradiente en el punto adelantado ``w + μ·v``): sigue siendo descenso de gradiente,
pero llega al mismo óptimo que scikit-learn en unos miles de iteraciones.

La penalización ``w/(C·n)`` reproduce la de scikit-learn (parámetro ``C``; el sesgo ``b`` no se
penaliza), de modo que ambos modelos minimizan la misma función y deben coincidir.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoide estable: evita el desbordamiento de exp() con valores muy grandes."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticRegressionGD:
    """Regresión logística binaria con descenso de gradiente por lotes (con momento de Nesterov).

    Parámetros
    ----------
    lr : tasa de aprendizaje. Con ``None`` se usa 1/L, donde L es la constante de Lipschitz del
         gradiente (λmax(XᵀX)/(4n) + 1/(C·n)); es el paso más grande que garantiza estabilidad.
    momentum : coeficiente μ del momento de Nesterov (0 = descenso de gradiente simple).
    max_iter : máximo de iteraciones (cada una usa todo el conjunto: gradiente "por lotes").
    tol : se detiene cuando la norma del gradiente es menor que este valor.
    C : inversa de la fuerza de regularización L2 (igual que en scikit-learn).
    """

    def __init__(self, lr: float | None = None, momentum: float = 0.99, max_iter: int = 20000,
                 tol: float = 1e-7, C: float = 1.0):
        self.lr = lr
        self.momentum = momentum
        self.max_iter = max_iter
        self.tol = tol
        self.C = C
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.classes_ = np.array([0, 1])
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0
        self.lr_: float = 0.0

    def _loss(self, w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray) -> float:
        n = len(y)
        p = np.clip(_sigmoid(X @ w + b), 1e-12, 1 - 1e-12)
        ce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return float(ce + (w @ w) / (2.0 * self.C * n))

    def fit(self, X, y) -> "LogisticRegressionGD":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        if self.lr is None:
            Xa = np.column_stack([X, np.ones(n)])
            lam_max = float(np.linalg.eigvalsh(Xa.T @ Xa / n).max())
            self.lr_ = 1.0 / (lam_max / 4.0 + 1.0 / (self.C * n))
        else:
            self.lr_ = float(self.lr)

        w = np.zeros(d)
        b = 0.0
        vw = np.zeros(d)
        vb = 0.0
        mu = self.momentum
        self.loss_history_ = []
        it = 0
        for it in range(1, self.max_iter + 1):
            wl, bl = w + mu * vw, b + mu * vb              # punto adelantado (Nesterov)
            err = _sigmoid(X @ wl + bl) - y
            grad_w = X.T @ err / n + wl / (self.C * n)
            grad_b = float(err.mean())
            vw = mu * vw - self.lr_ * grad_w
            vb = mu * vb - self.lr_ * grad_b
            w = w + vw
            b = b + vb
            self.loss_history_.append(self._loss(w, b, X, y))
            if np.sqrt(grad_w @ grad_w + grad_b ** 2) < self.tol:
                break
        self.coef_, self.intercept_, self.n_iter_ = w, b, it
        return self

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)
