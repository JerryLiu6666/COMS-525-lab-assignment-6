import numpy as np
import math
import matplotlib.pyplot as plt

def GaussElimination(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    n = A.shape[0]
    if A.shape[1] != n:
        raise ValueError("A must be a square matrix.")
    if b.shape[0] != n:
        raise ValueError("b must have the same length as A dimension.")
    
    for k in range(n - 1):
        # find pivot row
        pivot_row = k + np.argmax(np.abs(A[k:, k]))
        if abs(A[pivot_row, k]) < 1e-15:
            raise ValueError("Matrix is singular or nearly singular (zero pivot).")

        # swap rows if needed
        if pivot_row != k:
            A[[k, pivot_row], :] = A[[pivot_row, k], :]
            b[[k, pivot_row]] = b[[pivot_row, k]]

        # eliminate entries below pivot
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] = A[i, k:] - m * A[k, k:]
            b[i] = b[i] - m * b[k]

    if abs(A[n - 1, n - 1]) < 1e-15:
        raise ValueError("Matrix is singular or nearly singular (zero pivot).")

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = np.dot(A[i, i + 1:], x[i + 1:])
        x[i] = (b[i] - s) / A[i, i]

    return x

def LeastSquareApprox(x, f, n):
    x = np.array(x, dtype=float)
    f = np.array(f, dtype=float)

    m = x.shape[0]
    if f.shape[0] != m:
        raise ValueError("x and f must have the same length.")
    if n < 0:
        raise ValueError("n must be non-negative.")

    # Build matrix (in increasing powers)
    V = np.zeros((m, n + 1), dtype=float)
    V[:, 0] = 1.0
    for j in range(1, n + 1):
        V[:, j] = V[:, j - 1] * x  # x^j

    # Normal equations
    A = V.T @ V
    b = V.T @ f

    # Solve using my GaussElimination
    c = GaussElimination(A, b)
    return c

def poly_eval(c, x):
    # p(x) = c0 + c1 x + ... + cn x^n
    x = np.array(x, dtype=float)
    y = np.zeros_like(x, dtype=float)
    power = np.ones_like(x, dtype=float)
    for k in range(len(c)):
        y += c[k] * power
        power *= x
    return y

if __name__ == "__main__":
    n = 5
    x = np.linspace(-math.pi, math.pi, 51)
    f = np.cos(x)

    c = LeastSquareApprox(x, f, n)
    p = poly_eval(c, x)

    # print coefficients
    print("Least squares polynomial degree =", n)
    for k, ck in enumerate(c):
        print(f"c[{k}] = {ck:.12e}")

    # plot
    plt.figure()
    plt.plot(x, f, marker="o", linestyle="-", label="f(x)=cos(x)")
    plt.plot(x, p, marker="s", linestyle="--", label="p(x) least squares (deg 5)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Least squares approximation of cos(x) using a degree 5 polynomial")
    plt.grid(True)
    plt.legend()

    # save figure 
    plt.savefig("least_squares_cos_deg5.png", dpi=200)
    plt.show()
