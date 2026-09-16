"""
Tests for src/pca_whitening.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from src.pca_whitening import (
    compute_correlation_matrix,
    eigendecompose,
    compute_modes,
    validate_whitening,
    align_eigenvector_signs,
    rolling_window_pca,
)


def make_test_M(K: int = 10, T: int = 10000, seed: int = 42):
    """Generate normalized return matrix for testing."""
    rng = np.random.default_rng(seed)
    M = rng.normal(0, 1, (K, T))
    M -= M.mean(axis=1, keepdims=True)
    M /= M.std(axis=1, keepdims=True)
    return M


def test_correlation_matrix_symmetric():
    """C must be symmetric."""
    M = make_test_M()
    C = compute_correlation_matrix(M)
    assert np.allclose(C, C.T, atol=1e-12)


def test_correlation_matrix_diagonal_approx_one():
    """Diagonal elements should be approximately 1 for normalized returns."""
    M = make_test_M(K=5, T=100000)
    C = compute_correlation_matrix(M)
    assert np.allclose(np.diag(C), 1.0, atol=0.01)


def test_correlation_matrix_positive_semidefinite():
    """All eigenvalues of C should be >= 0."""
    M = make_test_M(K=10, T=5000)
    C = compute_correlation_matrix(M)
    eigenvalues = np.linalg.eigvalsh(C)
    assert np.all(eigenvalues >= -1e-10), f"Negative eigenvalue: {eigenvalues.min()}"


def test_eigendecompose_descending_order():
    """Eigenvalues should be sorted in descending order."""
    M = make_test_M(K=10, T=5000)
    C = compute_correlation_matrix(M)
    eigenvalues, _ = eigendecompose(C)
    assert np.all(np.diff(eigenvalues) <= 0), "Eigenvalues not descending"


def test_eigendecompose_reconstruction():
    """C should be reconstructable as U Lambda U^T."""
    M = make_test_M(K=8, T=5000)
    C = compute_correlation_matrix(M)
    lam, U = eigendecompose(C)
    C_reconstructed = U @ np.diag(lam) @ U.T
    assert np.allclose(C, C_reconstructed, atol=1e-8)


def test_eigendecompose_orthogonal_U():
    """Eigenvector matrix U should be orthogonal: U^T U = I."""
    M = make_test_M(K=6, T=5000)
    C = compute_correlation_matrix(M)
    lam, U = eigendecompose(C)
    assert np.allclose(U.T @ U, np.eye(len(lam)), atol=1e-10)


def test_compute_modes_shape():
    """Mode matrix R should have shape (K, T)."""
    K, T = 8, 5000
    M = make_test_M(K, T)
    C = compute_correlation_matrix(M)
    lam, U = eigendecompose(C)
    R = compute_modes(M, lam, U)
    assert R.shape == (K, T)


def test_whitening_validated():
    """Whitened modes should satisfy RR^T/T ≈ I."""
    K, T = 10, 50000
    M = make_test_M(K, T)
    C = compute_correlation_matrix(M)
    lam, U = eigendecompose(C)
    R = compute_modes(M, lam, U)
    is_whitened, frob_error = validate_whitening(R, tol=0.05)
    assert is_whitened, f"Not whitened: Frobenius error = {frob_error:.4f}"
    assert frob_error < 0.05


def test_whitening_frob_error_small():
    """Frobenius error of RR^T/T - I should be very small for large T."""
    K, T = 5, 200000
    M = make_test_M(K, T, seed=99)
    C = compute_correlation_matrix(M)
    lam, U = eigendecompose(C)
    R = compute_modes(M, lam, U)
    _, frob_error = validate_whitening(R)
    assert frob_error < 0.01, f"Frobenius error too large: {frob_error:.6f}"


def test_align_eigenvector_signs():
    """After alignment, dot product with reference should be >= 0."""
    K = 5
    rng = np.random.default_rng(0)
    U_ref = rng.normal(0, 1, (10, K))
    U_ref /= np.linalg.norm(U_ref, axis=0)
    U_new = U_ref.copy()
    # Flip some signs
    U_new[:, 0] = -U_new[:, 0]
    U_new[:, 2] = -U_new[:, 2]
    U_aligned = align_eigenvector_signs(U_new, U_ref)
    for k in range(K):
        assert np.dot(U_aligned[:, k], U_ref[:, k]) >= 0


def test_rolling_window_pca_n_windows():
    """Number of windows should be n_days // window_days."""
    K, n_days, t_day = 5, 30, 100
    M = make_test_M(K, n_days * t_day)
    results = rolling_window_pca(M, n_days, t_day, window_days=10)
    assert len(results) == 3  # 30 // 10 = 3


def test_rolling_window_pca_eigenvalue_structure():
    """Each window should return K eigenvalues."""
    K, n_days, t_day = 5, 20, 200
    M = make_test_M(K, n_days * t_day)
    results = rolling_window_pca(M, n_days, t_day, window_days=10)
    for w in results:
        assert len(w["eigenvalues"]) == K
        assert w["eigenvectors"].shape == (K, K)
        assert np.all(np.diff(w["eigenvalues"]) <= 0)  # descending
