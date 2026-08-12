import numpy as np

def qr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perform `A = QR` factorization.
    
    Parameters
    ----------
    A: np.ndarray, shape (m, n), function assume that has full column rank

    Returns
    -------
    Q: np.ndarray, shape (m, n), orthonormal matrix with `A` columns directions encoded
    R: np.ndarray, shape (n, n), upper right triangular matrix, with `A` columns magnitude encoded
    """

    Af = np.asfortranarray(A)
    m, n = Af.shape
    Q = np.empty((m, n))
    R = np.empty((n, n))

    for i in range(n):
        v = Af[:, i].copy()
        if i > 0:
            Qi = Q[:, :i]
            v -= Qi @ (Qi.T @ v)

        Q[:, i] = v / np.linalg.norm(v)
    
    R = Q.T @ Af

    return Q, R