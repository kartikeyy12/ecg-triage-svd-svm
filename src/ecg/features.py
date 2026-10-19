"""Feature extraction for the beat classifier (a scikit-learn transformer).

Input rows are [234 beat samples | 5 RR features]. Kinds:
  raw          beat samples as they are
  pca          SVD-PCA coefficients of the beat (from-scratch SVDPCA)
  tsvd         truncated-SVD coefficients (no centring; from-scratch TruncatedSVDNP)
  pca_wavelet  PCA coefficients + db4 wavelet band powers (time-frequency features)
RR features (previous RR, next RR, local mean RR and the two ratios) are appended when use_rr is True.
The basis is learned in fit() only, so cross-validation never leaks the held-out records.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import numpy as np
import pywt
from sklearn.base import BaseEstimator, TransformerMixin

from .beats import BEAT_LEN
from .svdpca import SVDPCA, TruncatedSVDNP

RR_COLS = ("rr_prev", "rr_next", "local_mean", "ratio_prev", "ratio_next")
KINDS = ("raw", "pca", "tsvd", "pca_wavelet")
WAVELET_LEVEL = 4


def wavelet_band_powers(beats: np.ndarray, wavelet: str = "db4", level: int = WAVELET_LEVEL) -> np.ndarray:
    """log(1 + mean squared coefficient) of each db4 sub-band: level+1 features per beat."""
    coeffs = pywt.wavedec(np.asarray(beats, dtype=np.float64), wavelet, level=level, axis=1)
    return np.log1p(np.column_stack([np.mean(c**2, axis=1) for c in coeffs]))


def n_features_out(kind: str, n_components: int | None, use_rr: bool) -> int:
    base = BEAT_LEN if kind == "raw" else int(n_components)
    if kind == "pca_wavelet":
        base += WAVELET_LEVEL + 1
    return base + (len(RR_COLS) if use_rr else 0)


class FeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, kind: str = "pca", n_components: int | None = 20, use_rr: bool = True,
                 wavelet: str = "db4") -> None:
        self.kind = kind
        self.n_components = n_components
        self.use_rr = use_rr
        self.wavelet = wavelet

    def fit(self, X: np.ndarray, y=None) -> "FeatureExtractor":
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        beats = np.asarray(X, dtype=np.float64)[:, :BEAT_LEN]
        self.proj_ = None
        if self.kind in ("pca", "pca_wavelet"):
            self.proj_ = SVDPCA(self.n_components).fit(beats)
        elif self.kind == "tsvd":
            self.proj_ = TruncatedSVDNP(self.n_components).fit(beats)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        beats, rr = X[:, :BEAT_LEN], X[:, BEAT_LEN:]
        parts = [beats if self.proj_ is None else self.proj_.transform(beats)]
        if self.kind == "pca_wavelet":
            parts.append(wavelet_band_powers(beats, self.wavelet))
        if self.use_rr:
            parts.append(rr)
        return np.hstack(parts)
