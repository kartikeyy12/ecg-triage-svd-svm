import numpy as np
import pytest
from sklearn.decomposition import PCA, TruncatedSVD

from ecg.svdpca import SVDPCA, TruncatedSVDNP


def _data(n=400, d=30, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 6)) * np.array([5, 4, 3, 2, 1, 0.5])
    mix = rng.normal(size=(6, d))
    return latent @ mix + 0.05 * rng.normal(size=(n, d)) + rng.normal(size=d) * 3


def _align(a, b):
    """Flip columns of a so they match b (components are only defined up to sign)."""
    s = np.sign(np.sum(a * b, axis=0))
    s[s == 0] = 1
    return a * s


@pytest.mark.parametrize("k", [1, 5, 10, 30])
def test_pca_matches_sklearn(k):
    X = _data()
    mine = SVDPCA(k).fit(X)
    ref = PCA(n_components=k, svd_solver="full").fit(X)
    np.testing.assert_allclose(mine.mean_, ref.mean_, atol=1e-12)
    np.testing.assert_allclose(mine.singular_values_, ref.singular_values_, rtol=1e-9)
    np.testing.assert_allclose(mine.explained_variance_, ref.explained_variance_, rtol=1e-9)
    np.testing.assert_allclose(mine.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-9)
    np.testing.assert_allclose(np.abs(mine.components_), np.abs(ref.components_), atol=1e-8)
    Z_mine, Z_ref = mine.transform(X), ref.transform(X)
    np.testing.assert_allclose(_align(Z_mine, Z_ref), Z_ref, atol=1e-7)
    np.testing.assert_allclose(mine.inverse_transform(Z_mine), ref.inverse_transform(Z_ref), atol=1e-7)


def test_pca_components_orthonormal_and_full_rank_reconstruction():
    X = _data()
    p = SVDPCA().fit(X)
    np.testing.assert_allclose(p.components_ @ p.components_.T, np.eye(p.n_components_), atol=1e-10)
    np.testing.assert_allclose(p.reconstruct(X), X, atol=1e-8)
    assert p.reconstruction_error(X).max() < 1e-8


def test_reconstruction_error_decreases_with_k():
    X = _data()
    errs = [SVDPCA(k).fit(X).reconstruction_error(X).mean() for k in (1, 3, 6, 12)]
    assert all(a > b for a, b in zip(errs, errs[1:]))


def test_qr_path_equals_direct_svd_path():
    tall = _data(n=500, d=20)              # n > 2d -> QR shortcut
    wide_like = tall[:30]                  # n < 2d -> direct SVD
    for X in (tall, wide_like):
        a = SVDPCA(5).fit(X)
        Xc = X - X.mean(axis=0)
        _, S, _ = np.linalg.svd(Xc, full_matrices=False)
        np.testing.assert_allclose(a.singular_values_, S[:5], rtol=1e-9)


def test_artifact_has_larger_reconstruction_error_than_clean():
    rng = np.random.default_rng(1)
    clean = _data(n=600, d=40, seed=2)
    p = SVDPCA(6).fit(clean)
    noisy = clean[:100] + rng.normal(scale=4.0, size=(100, 40))
    assert p.reconstruction_error(noisy).mean() > 3 * p.reconstruction_error(clean[100:200]).mean()


def test_n_components_for_variance():
    p = SVDPCA().fit(_data())
    k = p.n_components_for_variance(0.95)
    cum = np.cumsum(p.all_explained_variance_ratio_)
    assert cum[k - 1] >= 0.95 and (k == 1 or cum[k - 2] < 0.95)


@pytest.mark.parametrize("k", [1, 4, 10])
def test_truncated_svd_matches_sklearn(k):
    X = _data()
    mine = TruncatedSVDNP(k).fit(X)
    ref = TruncatedSVD(n_components=k, algorithm="arpack", random_state=0).fit(X)
    np.testing.assert_allclose(mine.singular_values_, ref.singular_values_, rtol=1e-7)
    np.testing.assert_allclose(mine.explained_variance_, ref.explained_variance_, rtol=1e-7)
    np.testing.assert_allclose(mine.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-7)
    Z_mine, Z_ref = mine.transform(X), ref.transform(X)
    np.testing.assert_allclose(_align(Z_mine, Z_ref), Z_ref, atol=1e-6)


def test_input_validation():
    with pytest.raises(RuntimeError):
        SVDPCA(2).transform(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        SVDPCA(0).fit(np.random.default_rng(0).normal(size=(10, 4)))
    with pytest.raises(ValueError):
        SVDPCA(2).fit(np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]]))
    p = SVDPCA(2).fit(np.random.default_rng(0).normal(size=(10, 4)))
    with pytest.raises(ValueError):
        p.transform(np.zeros((3, 5)))
