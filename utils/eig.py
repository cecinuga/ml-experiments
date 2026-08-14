import numpy as np
from utils.qr import qr

def eig(A: np.ndarray, max_iter: int, atol: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvector for a given matrix `A`.
    
    Parameters
    ----------
    A: `np.ndarray`, `(n, n)`, the functions assume it's square matrices.
    
    max_iter: `int`, the maximum number of iteration the functions does.

    atol: `float`, absolute tollerance of `i` and `i+1` eigenvalue
    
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
    convergence = False
    while i < max_iter and not convergence:
        l_eigv = np.diagonal(Ak).reshape(-1, 1)

        Q, R = qr(Ak)
        Ak = R @ Q

        i += 1

        eigv = np.diagonal(Ak).reshape(-1, 1)
        convergence = np.allclose(l_eigv, eigv, atol=atol)



    return eigv, eigenvectors

def eigsym(A: np.ndarray, max_iter: int, atol: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvectors for a given symmetric matrix `A`.
    
    Parameters
    ----------
    A: `np.ndarray`, `(n, n)`, the functions assume it's symmetric square matrices.
    
    max_iter: `int`, the maximum number of iteration the functions does.

    atol: `float`, absolute tollerance of `i` and `i+1` eigenvalue

    Returns
    ------
    The eigenvectors are normalized to `1`.
    
    eigenvalues: `np.ndarray`, `(n, 1)`
    
    eigenvectors: `np.ndarray`, `(n, n)`
    """

    # Square matrix assumption
    m, n = A.shape
    assert m == n
    
    Ak = np.copy(A)
    V = np.eye(m, n)

    i = 0
    convergence = False
    while i < max_iter and not convergence:
        l_eigv = np.diagonal(Ak).reshape(-1, 1)

        Q, R = qr(Ak)
        Ak = R @ Q
        V @= Q
        i += 1

        eigv = np.diagonal(Ak).reshape(-1, 1)
        convergence = np.allclose(l_eigv, eigv, atol=atol)

    eigenvectors = V
    
    return eigv, eigenvectors
