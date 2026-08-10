import numpy as np

def factorize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """perform X = QR factorization. this function assume that X has independent columns"""

    Xf = np.asfortranarray(X)
    m, n = Xf.shape
    Q = np.empty((m, n))
    R = np.empty((n, n))

    for i in range(n):
        v = Xf[:, i].copy()
        if i > 0:
            Qi = Q[:, :i]
            v -= Qi @ (Qi.T @ v)

        Q[:, i] = v / np.linalg.norm(v)
    
    R = Q.T @ Xf

    return Q, R