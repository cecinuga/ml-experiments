import numpy as np
from utils.qr import qr

def eig(A: np.ndarray, max_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvector for a given matrix `A`.
    
    Parameters
    ----------
    A: np.ndarray, (n, n), the functions assume it's square matrices.
    
    max_iter: int, the maximum number of iteration the functions does.

    Returs
    ------
    The eigenvectors are normalized to 1.
    
    eigenvalues: np.ndarray, (n, 1)
    
    eigenvectors: np.ndarray, (n, n)
    """

    # Square matrix assumption
    m, n = A.shape
    assert m == n

def eigsym(A: np.ndarray, max_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvectors for a given symmetric matrix `A`.
    
    Parameters
    ----------
    A: np.ndarray, (n, n), the functions assume it's symmetric square matrices.
    
    max_iter: int, the maximum number of iteration the functions does.

    Returs
    ------
    The eigenvectors are normalized to 1.
    
    eigenvalues: np.ndarray, (n, 1)
    
    eigenvectors: np.ndarray, (n, n)
    """

    # Square matrix assumption
    m, n = A.shape
    assert m == n

    i = 0
    E = np.copy(A)
    V = np.eye(m, n)
    while i < max_iter:
        Q, R = qr(E)
        E = R @ Q
        V @= Q
        i += 1

    eigenvalues = np.diagonal(E).reshape(-1, 1)
    eigenvectors = V
    
    return eigenvalues, eigenvectors
