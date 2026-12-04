from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .config import RANDOM_STATE, JITTER_FACTOR_SIGMA, SMOTE_K


def gaussian_jitter(X: np.ndarray, y: np.ndarray, minority_label=1, factor_sigma=JITTER_FACTOR_SIGMA,
                    random_state=RANDOM_STATE, sampling_strategy=1.0):
    """Controlled Gaussian jitter to minority class samples in numeric feature space.
    sampling_strategy: target minority/majority ratio after augmentation (e.g. 0.55).
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    minority_idx = np.where(y == minority_label)[0]
    majority_idx = np.where(y != minority_label)[0]
    n_min, n_maj = len(minority_idx), len(majority_idx)
    if n_min == 0 or n_maj == 0:
        return X.copy(), y.copy(), {"generated": 0}
    target_min = int(np.floor(n_maj * sampling_strategy))
    n_generate = max(0, target_min - n_min)
    if n_generate == 0:
        return X.copy(), y.copy(), {"generated": 0, "factor_sigma": factor_sigma, "sampling_strategy": sampling_strategy}
    chosen = rng.choice(minority_idx, size=n_generate, replace=True)
    base = X[chosen]
    std = X[minority_idx].std(axis=0)
    std = np.where(std == 0, 1e-6, std)
    noise = rng.normal(0.0, factor_sigma * std, size=base.shape)
    X_new = base + noise
    y_new = np.full(n_generate, minority_label, dtype=y.dtype)
    X_aug = np.vstack([X, X_new])
    y_aug = np.concatenate([y, y_new])
    return X_aug, y_aug, {"generated": int(n_generate), "factor_sigma": factor_sigma, "sampling_strategy": sampling_strategy}


def smote_oversample(X: np.ndarray, y: np.ndarray, minority_label=1, k=SMOTE_K, random_state=RANDOM_STATE,
                     sampling_strategy=1.0):
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    minority_idx = np.where(y == minority_label)[0]
    majority_idx = np.where(y != minority_label)[0]
    n_min, n_maj = len(minority_idx), len(majority_idx)
    if n_min == 0 or n_maj == 0:
        return X.copy(), y.copy(), {"generated": 0}
    target_min = int(np.floor(n_maj * sampling_strategy))
    n_generate = max(0, target_min - n_min)
    if n_generate == 0:
        return X.copy(), y.copy(), {"generated": 0, "k": k, "sampling_strategy": sampling_strategy}
    k_eff = min(k, n_min - 1)
    if k_eff < 1:
        return gaussian_jitter(X, y, minority_label=minority_label, random_state=random_state, sampling_strategy=sampling_strategy)
    X_min = X[minority_idx]
    nn = NearestNeighbors(n_neighbors=k_eff + 1)
    nn.fit(X_min)
    # np.asarray: kneighbors devuelve un ndarray cuando return_distance=False (evita falsos
    # avisos de tipo en el editor al indexar).
    idx = np.asarray(nn.kneighbors(X_min, return_distance=False))
    # Se descarta el propio punto por su indice, no por posicion: con puntos duplicados
    # el primer vecino puede ser otra copia y [:, 1:] dejaria al propio punto como "vecino".
    not_self = idx != np.arange(n_min)[:, None]
    neigh_ind = np.array([row[mask][:k_eff] for row, mask in zip(idx, not_self)])
    synth = []
    for _ in range(n_generate):
        i = rng.integers(0, n_min)
        j = rng.choice(neigh_ind[i])
        gap = rng.random()
        x_new = X_min[i] + gap * (X_min[j] - X_min[i])
        synth.append(x_new)
    X_new = np.vstack(synth)
    y_new = np.full(n_generate, minority_label, dtype=y.dtype)
    return np.vstack([X, X_new]), np.concatenate([y, y_new]), {"generated": int(n_generate), "k": int(k_eff), "sampling_strategy": sampling_strategy}
