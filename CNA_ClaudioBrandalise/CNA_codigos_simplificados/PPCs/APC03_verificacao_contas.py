
import math
import numpy as np

np.set_printoptions(linewidth=150, precision=8, suppress=True)


# ---------------- MÉTODOS ----------------
def lu(A):
    n = len(A)
    U = np.array(A, float); L = np.eye(n); flops = 0
    for k in range(n - 1):
        for i in range(k + 1, n):
            L[i, k] = U[i, k]/U[k, k]; flops += 1
            for j in range(k + 1, n):
                U[i, j] -= L[i, k]*U[k, j]; flops += 2
            U[i, k] = 0.0
    return L, U, flops


def progressiva(L, b):
    y = np.zeros(len(b)); flops = 0
    for i in range(len(b)):
        s = b[i]
        for j in range(i):
            s -= L[i, j]*y[j]; flops += 2
        y[i] = s/L[i, i]; flops += 1
    return y, flops


def regressiva(U, y):
    n = len(y); x = np.zeros(n); flops = 0
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= U[i, j]*x[j]; flops += 2
        x[i] = s/U[i, i]; flops += 1
    return x, flops


def thomas(e, f, g, r):
    e, f, r = e.copy(), f.copy(), r.copy()
    n = len(f); flops = 0
    print("  laço 1 (decomposição):")
    for k in range(1, n):
        e[k] = e[k]/f[k-1]; f[k] = f[k] - e[k]*g[k-1]; flops += 3
        print(f"    k = {k+1}: e_k = {e[k]:.8f}  f_k = {f[k]:.8f}")
    print("  laço 2 (progressiva):")
    for k in range(1, n):
        r[k] = r[k] - e[k]*r[k-1]; flops += 2
        print(f"    k = {k+1}: r_k = {r[k]:.8f}")
    print("  laço 3 (regressiva):")
    x = np.zeros(n)
    x[-1] = r[-1]/f[-1]; flops += 1
    print(f"    k = {n}: x_k = {x[-1]:.8f}")
    for k in range(n - 2, -1, -1):
        x[k] = (r[k] - g[k]*x[k+1])/f[k]; flops += 3
        print(f"    k = {k+1}: x_k = {x[k]:.8f}")
    return x, flops


def cholesky(A):
    n = len(A); L = np.zeros((n, n))
    for k in range(n):
        for i in range(k):
            L[k, i] = (A[k, i] - sum(L[i, j]*L[k, j] for j in range(i))) / L[i, i]
        L[k, k] = math.sqrt(A[k, k] - sum(L[k, j]**2 for j in range(k)))
    return L


def gauss_seidel(A, b, x, tol_pct, lam=1.0, max_iter=100):
    n = len(b); x = np.array(x, float)
    print(f"  {'k':>3} " + " ".join(f"{'x'+str(i+1):>12}" for i in range(n)) + f" {'erro [%]':>10}")
    for k in range(1, max_iter + 1):
        erro = 0.0
        for i in range(n):
            antigo = x[i]
            novo = (b[i] - sum(A[i, j]*x[j] for j in range(n) if j != i)) / A[i, i]
            x[i] = lam*novo + (1 - lam)*antigo
            if x[i] != 0:
                erro = max(erro, abs((x[i] - antigo)/x[i])*100)
        print(f"  {k:3d} " + " ".join(f"{v:12.6f}" for v in x) + f" {erro:10.4f}")
        if erro < tol_pct:
            break
    return x


# ---------------- ITEM 1 ----------------
print("ITEM 1 - Inversa por LU")
A = np.array([[3.0, -0.1, -0.2], [0.1, 7.0, -0.3], [0.3, -0.2, 10.0]])
L, U, _ = lu(A)
print("L =\n", L, "\nU =\n", U)
Ainv = np.zeros((3, 3))
for j in range(3):
    e = np.eye(3)[:, j]
    y, _ = progressiva(L, e)
    Ainv[:, j], _ = regressiva(U, y)
    print(f"coluna {j+1}: y = {y}   x = {Ainv[:, j]}")
print("A^-1 =\n", Ainv)
print(f"max|A A^-1 - I| = {abs(A @ Ainv - np.eye(3)).max():.2e}")

# ---------------- ITEM 2 ----------------
print("\nITEM 2 - Tridiagonal 4x4: LU x Thomas")
A = np.array([[2.04, -1, 0, 0], [-1, 2.04, -1, 0], [0, -1, 2.04, -1], [0, 0, -1, 2.04]])
b = np.array([40.8, 0.8, 0.8, 200.8])
L, U, f1 = lu(A)
y, f2 = progressiva(L, b)
x_lu, f3 = regressiva(U, y)
print("x (LU) =", x_lu.round(4))
e = np.r_[0, np.diag(A, -1)]       # subdiagonal (e[0] não existe)
f = np.diag(A).copy()              # diagonal
g = np.r_[np.diag(A, 1), 0]        # superdiagonal (g[n-1] não existe)
x_th, f_th = thomas(e, f, g, b)
print("x (Thomas) =", x_th.round(4))
print(f"FLOPs: LU completa = {f1 + f2 + f3}   Thomas = {f_th}  (8n - 7 = {8*4 - 7})")

# ---------------- ITEM 3 ----------------
print("\nITEM 3 - Cholesky")
A = np.array([[6.0, 15.0, 55.0], [15.0, 55.0, 225.0], [55.0, 225.0, 979.0]])
b = A @ np.array([1.0, 2.0, 3.0])          # solução escolhida: (1, 2, 3)
L = cholesky(A)
print("L =\n", L)
print(f"max|L L^T - A| = {abs(L @ L.T - A).max():.2e}")
y, _ = progressiva(L, b)
x, _ = regressiva(L.T, y)
print("L y = b   -> y =", y)
print("L^T x = y -> x =", x)

# ---------------- ITEM 4 ----------------
print("\nITEM 4 - Gauss-Seidel (erro relativo < 5 %)")
A = np.array([[2, -6, -1], [-3, -1, 7], [-8, 1, -2]], float)
b = np.array([-38, -34, -20], float)
ordem = [2, 0, 1]                  # reordena para dominância diagonal: eq. 3, 1, 2
A, b = A[ordem], b[ordem]
print("A reordenada =\n", A, "\nb =", b)
for lam in (1.0, 1.2):
    print(f"lambda = {lam}")
    x = gauss_seidel(A, b, [0, 0, 0], 5.0, lam)
    print(f"  x = {x.round(5)}   (exata: [4, 8, -2])")
