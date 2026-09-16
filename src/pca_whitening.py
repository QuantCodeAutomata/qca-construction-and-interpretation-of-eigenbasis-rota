"""
PCA whitening of the normalized return panel.

Implements:
  C = (1/T) M M^T            -- Pearson correlation matrix
  C = U Lambda U^T           -- eigendecomposition (scipy.linalg.eigh)
  R = Lambda^{-1/2} U^T M    -- rotated, variance-normalized modes
  Validation: (1/T) R R^T ≈ I
"""
import numpy as np
from scipy import linalg
from typing import Tuple


def compute_correlation_matrix(M: np.ndarray) -> np.ndarray:
    """
    Compute the Pearson correlation matrix C = (1/T) M M^T.

    Parameters
    ----------
    M : np.ndarray, shape (K, T)
        Normalized return matrix (zero mean, unit variance per row).

    Returns
    -------
    C : np.ndarray, shape (K, K)
        Symmetric correlation matrix.
    """
    K, T = M.shape
    # Efficient computation using matrix multiply
    C = (M @ M.T) / T
    return C


def eigendecompose(
    C: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Eigendecompose symmetric matrix C = U Lambda U^T, sorted descending.

    Uses scipy.linalg.eigh (guaranteed real eigenvalues for symmetric matrices).
    # Using scipy.linalg.eigh — Context7 confirmed for symmetric eigendecomposition

    Parameters
    ----------
    C : np.ndarray, shape (K, K)
        Symmetric positive semidefinite matrix.

    Returns
    -------
    eigenvalues : np.ndarray, shape (K,)
        Eigenvalues in descending order.
    eigenvectors : np.ndarray, shape (K, K)
        Eigenvectors as columns, sorted to match eigenvalues.
    """
    # eigh returns ascending order; reverse for descending
    eigenvalues, eigenvectors = linalg.eigh(C)
    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Clip any tiny negative eigenvalues to zero (numerical noise)
    eigenvalues = np.maximum(eigenvalues, 0.0)

    return eigenvalues, eigenvectors


def compute_modes(
    M: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
) -> np.ndarray:
    """
    Compute rotated, variance-normalized mode matrix.

    R = Lambda^{-1/2} U^T M

    where Lambda is diagonal with eigenvalues, U is the eigenvector matrix.

    Parameters
    ----------
    M : np.ndarray, shape (K, T)
        Normalized return matrix.
    eigenvalues : np.ndarray, shape (K,)
        Eigenvalues in descending order.
    eigenvectors : np.ndarray, shape (K, K)
        Eigenvectors as columns.

    Returns
    -------
    R : np.ndarray, shape (K, T)
        Mode matrix. R[k] is the k-th rotated, whitened mode series.
    """
    K = len(eigenvalues)
    # Lambda^{-1/2} diagonal
    lam_inv_sqrt = np.where(eigenvalues > 0, 1.0 / np.sqrt(eigenvalues), 0.0)

    # U^T M: shape (K, T)
    UT_M = eigenvectors.T @ M

    # Scale each row k by lam_inv_sqrt[k]
    R = lam_inv_sqrt[:, np.newaxis] * UT_M

    return R


def validate_whitening(
    R: np.ndarray,
    tol: float = 0.01,
) -> Tuple[bool, float]:
    """
    Validate that (1/T) R R^T approximately equals the identity matrix.

    Parameters
    ----------
    R : np.ndarray, shape (K, T)
        Mode matrix.
    tol : float
        Maximum allowed Frobenius norm of (RR^T/T - I).

    Returns
    -------
    is_whitened : bool
        True if whitening condition is satisfied.
    frob_error : float
        Frobenius norm of (RR^T/T - I_K).
    """
    K, T = R.shape
    gram = (R @ R.T) / T
    I_K = np.eye(K)
    frob_error = np.linalg.norm(gram - I_K, ord="fro")
    is_whitened = frob_error < tol
    return is_whitened, frob_error


def align_eigenvector_signs(
    U_new: np.ndarray,
    U_ref: np.ndarray,
) -> np.ndarray:
    """
    Align eigenvector signs to maximize correlation with a reference.

    For each column k, if dot(U_new[:, k], U_ref[:, k]) < 0, flip sign.

    Parameters
    ----------
    U_new : np.ndarray, shape (K, K)
        New eigenvectors to align.
    U_ref : np.ndarray, shape (K, K)
        Reference eigenvectors.

    Returns
    -------
    np.ndarray, shape (K, K)
        Sign-aligned eigenvectors.
    """
    U_aligned = U_new.copy()
    for k in range(U_new.shape[1]):
        if np.dot(U_new[:, k], U_ref[:, k]) < 0:
            U_aligned[:, k] = -U_new[:, k]
    return U_aligned


def rolling_window_pca(
    M: np.ndarray,
    n_days: int,
    t_day: int,
    window_days: int = 10,
) -> list:
    """
    Perform PCA on disjoint rolling windows of size window_days trading days.

    Parameters
    ----------
    M : np.ndarray, shape (K, T)
        Full normalized return matrix.
    n_days : int
        Total number of trading days.
    t_day : int
        Retained seconds per day.
    window_days : int
        Window size in trading days (default 10).

    Returns
    -------
    list of dicts with keys:
        'window_idx', 'eigenvalues', 'eigenvectors', 'start_day', 'end_day'
    """
    results = []
    n_windows = n_days // window_days
    for w in range(n_windows):
        start = w * window_days * t_day
        end = start + window_days * t_day
        M_window = M[:, start:end]
        C_window = compute_correlation_matrix(M_window)
        lam, U = eigendecompose(C_window)
        results.append({
            "window_idx": w,
            "eigenvalues": lam,
            "eigenvectors": U,
            "start_day": w * window_days,
            "end_day": (w + 1) * window_days - 1,
        })
    return results
