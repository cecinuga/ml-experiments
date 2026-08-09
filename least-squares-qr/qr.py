import numpy as np

def factorize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """This function assume that X has independent columns"""

    for i in range(X.shape[-1]):
        print()