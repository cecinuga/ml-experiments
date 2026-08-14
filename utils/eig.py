import numpy as np
from utils.qr import qr

def eig(A: np.ndarray, max_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvector for a given matrix `A`.
    
    Parameters
    ----------
    A: `np.ndarray`, `(n, n)`, the functions assume it's square matrices.
    
    max_iter: `int`, the maximum number of iteration the functions does.

    roc: `float`, rate of convergence, `0 < roc <= 1` lower means more precise
    
    Returs
    ------
    The eigenvectors are normalized to `1`.
    
    eigenvalues: `np.ndarray`, `(n, 1)`
    
    eigenvectors: `np.ndarray`, `(n, n)`
    """

    # Square matrix assumption
    m, n = A.shape
    assert m == n

    Ak = A.copy()

    i = 0
    while i < max_iter:
        l_eigv = np.diagonal(Ak).reshape(-1, 1)

        Q, R = qr(Ak)
        Ak = R @ Q

        i += 1

        eigv = np.diagonal(Ak).reshape(-1, 1)
        eig_upd = l_eigv - eigv
        eig_upd = (eig_upd.T @ eig_upd).flatten()


    return eigv, eigenvectors

def eigsym(A: np.ndarray, max_iter: int, roc: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvectors for a given symmetric matrix `A`.
    
    Parameters
    ----------
    A: `np.ndarray`, `(n, n)`, the functions assume it's symmetric square matrices.
    
    max_iter: `int`, the maximum number of iteration the functions does.

    roc: `float`, rate of convergence, `0 < roc <= 1` lower means more precise

    Returns
    ------
    The eigenvectors are normalized to `1`.
    
    eigenvalues: `np.ndarray`, `(n, 1)`
    
    eigenvectors: `np.ndarray`, `(n, n)`
    """

    # Square matrix assumption
    m, n = A.shape
    assert m == n
    assert roc > 0 and roc <= 1
    
    Ak = np.copy(A)
    V = np.eye(m, n)
    last_eigenvalue = []

    i = 0
    eig_upd = np.inf
    while i < max_iter and eig_upd > roc:
        l_eigv = np.diagonal(Ak).reshape(-1, 1)

        Q, R = qr(Ak)
        Ak = R @ Q
        V @= Q
        i += 1

        eigv = np.diagonal(Ak).reshape(-1, 1)
        eig_upd = l_eigv - eigv
        eig_upd = (eig_upd.T @ eig_upd).flatten()

    eigenvectors = V
    
    return eigv, eigenvectors
