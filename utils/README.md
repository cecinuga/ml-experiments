# least_squares.py

Solvers for the linear least squares problem `min ||Ax - b||_2`, given a full
column rank matrix `A` (shape `(m, n)`, `m >= n`) and a right-hand side vector
`b` (shape `(m,)`).

Both solvers return `x`, the vector of shape `(n,)` minimizing the residual.

## Functions

### `solve_normal_eq(A, b)`

Solves the least squares problem by forming and solving the normal equations
directly:

```
A^T @ A @ x = A^T @ b
```

`x` is obtained as `inv(A^T @ A) @ A^T @ b`.

This is the most direct approach, but explicitly forming `A^T @ A` squares
the condition number of `A`, making it less numerically stable than the QR
based solver below — prefer it only for well-conditioned, small problems.

### `solve_qr_normal_eq(A, b)`

Solves the same problem via QR factorization ([`qr`](qr.py)), avoiding the
explicit formation of `A^T @ A`:

```
A = QR
Rx = Q^T @ b
```

`x` is obtained as `inv(R) @ Q.T @ b`. Since `R` is upper triangular this is
better conditioned than the normal equations approach and is the preferred
solver for most cases.

## Usage

```python
import numpy as np
from utils import solve_normal_eq, solve_qr_normal_eq

A = np.random.randn(10, 3)
b = np.random.randn(10)

x1 = solve_normal_eq(A, b)
x2 = solve_qr_normal_eq(A, b)
```

## Requirements

- `A` must have full column rank (`n <= m`, linearly independent columns).
  Neither solver checks this; a rank-deficient `A` will make `A^T @ A` (or
  `R`) singular and the matrix inversion will fail or return garbage.

See [`least-squares-qr/main.ipynb`](../least-squares-qr/main.ipynb) for a
worked example and numerical comparison of the two methods.
