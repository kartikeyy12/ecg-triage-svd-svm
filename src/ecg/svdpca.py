"""PCA and truncated SVD implemented from scratch with NumPy's SVD.

SVDPCA          centred data -> principal components (what the ablation calls "PCA via SVD").
TruncatedSVDNP  uncentred data -> top-k singular triplets (the "TruncatedSVD" ablation arm).

Both expose a small scikit-learn-like API (fit / transform / inverse_transform /
fit_transform) plus `reconstruction_error`, which the SVD quality gate and the
personal baseline use as the per-beat artifact score. Rows are samples (beats),
columns are features (waveform samples).

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import numpy as np


def _as_2d_float(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array (n_samples, n_features), got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("input contains NaN or infinity")
    return X


def _svd_thin(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (singular values S, right singular vectors Vt) of X, thin SVD.

    For tall matrices the SVD is taken of the small triangular factor R from a QR
    decomposition (X = QR). X and R share singular values and right singular
    vectors, and this avoids building the huge n x d matrix U.
    """
    n, d = X.shape
    if n > 2 * d:
        R = np.linalg.qr(X, mode="r")
        _, S, Vt = np.linalg.svd(R, full_matrices=False)
    else:
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
    return S, Vt


def _flip_signs(Vt: np.ndarray) -> np.ndarray:
    """Make each component deterministic: its largest-magnitude entry is positive."""
    idx = np.argmax(np.abs(Vt), axis=1)
    signs = np.sign(Vt[np.arange(Vt.shape[0]), idx])
    signs[signs == 0] = 1.0
    return Vt * signs[:, None]


def _check_k(n_components: int | None, max_k: int) -> int:
    if n_components is None:
        return max_k
    if not isinstance(n_components, (int, np.integer)) or isinstance(n_components, bool):
        raise TypeError("n_components must be an int or None")
    if not 1 <= n_components <= max_k:
        raise ValueError(f"n_components must be in [1, {max_k}], got {n_components}")
    return int(n_components)


class SVDPCA:
    """Principal component analysis via the SVD of the mean-centred data matrix.

    X_c = X - mean = U S V^T.  Components are the rows of V^T, singular values S,
    explained variance S^2 / (n - 1), scores X_c V.
    """

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components

    # ---- fitting -----------------------------------------------------------------
    def fit(self, X: np.ndarray) -> "SVDPCA":
        X = _as_2d_float(X)
        n, d = X.shape
        if n < 2:
            raise ValueError("need at least 2 samples")
        k = _check_k(self.n_components, min(n, d))
        self.mean_ = X.mean(axis=0)
        S, Vt = _svd_thin(X - self.mean_)
        Vt = _flip_signs(Vt)
        self.n_samples_, self.n_features_ = n, d
        self.n_components_ = k
        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        var_all = S**2 / (n - 1)
        self.explained_variance_ = var_all[:k]
        total = var_all.sum()
        self.total_variance_ = float(total)
        self.explained_variance_ratio_ = self.explained_variance_ / total if total > 0 else np.zeros(k)
        self.all_explained_variance_ratio_ = var_all / total if total > 0 else np.zeros_like(var_all)
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    # ---- projection --------------------------------------------------------------
    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("SVDPCA is not fitted yet; call fit() first")

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scores: coordinates of each row in the principal subspace, shape (n, k)."""
        self._check_fitted()
        X = _as_2d_float(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {X.shape[1]}")
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Map scores back to the original feature space (low-rank reconstruction)."""
        self._check_fitted()
        Z = np.asarray(Z, dtype=np.float64)
        return Z @ self.components_ + self.mean_

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.inverse_transform(self.transform(X))

    def reconstruction_error(self, X: np.ndarray, relative: bool = False) -> np.ndarray:
        """Per-row L2 distance between X and its rank-k reconstruction (artifact score).

        relative=True divides by the row's L2 norm about the training mean.
        """
        X = _as_2d_float(X)
        err = np.linalg.norm(X - self.reconstruct(X), axis=1)
        if relative:
            denom = np.linalg.norm(X - self.mean_, axis=1)
            err = err / np.maximum(denom, np.finfo(np.float64).tiny)
        return err

    def n_components_for_variance(self, threshold: float) -> int:
        """Smallest k whose cumulative explained variance ratio reaches `threshold`."""
        self._check_fitted()
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        cum = np.cumsum(self.all_explained_variance_ratio_)
        return int(min(np.searchsorted(cum, threshold - 1e-12) + 1, cum.size))


class TruncatedSVDNP:
    """Truncated SVD (no centring): keeps the top-k singular triplets of X itself.

    X = U S V^T,  scores = X V_k,  reconstruction = scores V_k^T.
    `explained_variance_` follows scikit-learn: the variance of each score column.
    """

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, X: np.ndarray) -> "TruncatedSVDNP":
        X = _as_2d_float(X)
        n, d = X.shape
        k = _check_k(self.n_components, min(n, d))
        S, Vt = _svd_thin(X)
        Vt = _flip_signs(Vt)
        self.n_features_ = d
        self.n_components_ = k
        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        scores = X @ self.components_.T
        self.explained_variance_ = scores.var(axis=0)
        total = X.var(axis=0).sum()
        self.explained_variance_ratio_ = self.explained_variance_ / total if total > 0 else np.zeros(k)
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "components_"):
            raise RuntimeError("TruncatedSVDNP is not fitted yet; call fit() first")
        X = _as_2d_float(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {X.shape[1]}")
        return X @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, dtype=np.float64) @ self.components_

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        X = _as_2d_float(X)
        return np.linalg.norm(X - self.inverse_transform(self.transform(X)), axis=1)
