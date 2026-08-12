import numpy as np
from utils.qr import qr

def solve_normal_eq(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a least squares problem computing the normal equations: `A^T@Ax = A^T@b`. 
    
    Parameters
    ----------
    A: np.ndarray, shape (m, n), function assume that has full column rank
    b: np.ndarray, shape (m,), right-hand side vector

    Returns
    -------
    x: np.ndarray, shape(n,), least-squares solution.
    """

    Af = np.asfortranarray(A)
    x_ = np.linalg.inv(Af.T@Af) @ Af.T @ b
    
    return x_


def solve_qr_normal_eq(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a least squares problem first computing QR factorization, and finally solving normal equation: `Rx = Q^T@b`

    Parameters
    ----------
    A: np.ndarray, shape (m, n), function assume that has full column rank
    b: np.ndarray, shape (m,), right-hand side vector

    Returns
    -------
    x: np.ndarray, shape(n,), least-squares solution.
    """

    Q, R = qr(A)

    x_ = np.linalg.inv(R) @ Q.T @ b

    return x_