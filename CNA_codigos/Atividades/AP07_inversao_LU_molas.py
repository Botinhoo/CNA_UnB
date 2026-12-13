
import numpy as np
np.set_printoptions(linewidth=150, suppress=True)
import matplotlib.pyplot as plt

# ---------------- DADOS ----------------
k_2gdl = [1000.0, 500.0, 1000.0]                          # k0, k1, k2 [N/m]
k_5gdl = [1200.0, 800.0, 1500.0, 1000.0, 1800.0, 900.0]  # k0..k5 [N/m]
F = np.array([0.0, 100.0, 0.0, -50.0, 25.0])             # cargas [N]


def rigidez(k):
    """K tridiagonal de parede-mola-nó-...-nó-mola-parede (len(k)-1 nós)."""
    n = len(k) - 1
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] = k[i] + k[i + 1]
        if i < n - 1:
            K[i, i + 1] = K[i + 1, i] = -k[i + 1]
    return K


# ---------------- MÉTODO ----------------
def lu(A):
    """Doolittle: L com 1 na diagonal guarda os fatores da eliminação."""
    n = len(A)
    U = A.astype(float).copy()
    L = np.eye(n)
    for k in range(n - 1):
        if abs(U[k, k]) < 1e-12 * abs(A).max():
            raise ZeroDivisionError(f"pivô nulo na etapa k = {k+1} (matriz singular)")
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
            U[i, k] = 0.0
    if abs(U[-1, -1]) < 1e-12 * abs(A).max():
        raise ZeroDivisionError("último pivô ~ 0 (matriz singular)")
    return L, U


def resolver_lu(L, U, b):
    n = len(b)
    y = np.zeros(n)
    for i in range(n):                          # L y = b
        y[i] = b[i] - L[i, :i] @ y[:i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):              # U x = y
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]
    return x


def inversa_lu(A):
    L, U = lu(A)
    n = len(A)
    return np.column_stack([resolver_lu(L, U, np.eye(n)[:, j]) for j in range(n)])


# ---------------- PARTE 1: 2 GDL ----------------
K2 = rigidez(k_2gdl)
print("PARTE 1 - 2 GDL\nK =\n", K2)
det = K2[0, 0]*K2[1, 1] - K2[0, 1]*K2[1, 0]
C2_mao = np.array([[K2[1, 1], -K2[0, 1]], [-K2[1, 0], K2[0, 0]]]) / det
C2 = inversa_lu(K2)
print("C à mão =\n", C2_mao, "\nC por LU =\n", C2)
print(f"max|K C - I| = {abs(K2 @ C2 - np.eye(2)).max():.2e}")

# ---------------- PARTES 2-4: 5 GDL ----------------
K = rigidez(k_5gdl)
L, U = lu(K)
print("\nPARTES 2-4 - 5 GDL\nK =\n", K)
print("L =\n", L.round(6))
print("U =\n", U.round(6))
print(f"max|L U - K| = {abs(L @ U - K).max():.2e}")
C = inversa_lu(K)
print("C [mm/N] =\n", (C*1e3).round(6))
print(f"max|K C - I|   = {abs(K @ C - np.eye(5)).max():.2e}")
print(f"max|C - C^T|   = {abs(C - C.T).max():.2e}  (C é simétrica)")
u = C @ F
print(f"u = C F = {np.round(u*1e3, 6)} mm")
print(f"diferença para resolver K u = F direto: {abs(u - resolver_lu(L, U, F)).max():.2e}")

# ---------------- QUESTÃO f: mola k2 quase sem rigidez ----------------
k_mole = list(k_5gdl); k_mole[2] = 1.0
print("\nQuestão f - k2 = 1 N/m:  C [mm/N] =\n", (inversa_lu(rigidez(k_mole))*1e3).round(4))

# ---------------- QUESTÃO g: sem paredes ----------------
k_livre = list(k_5gdl); k_livre[0] = k_livre[-1] = 0.0
try:
    inversa_lu(rigidez(k_livre))
except ZeroDivisionError as erro:
    print("\nQuestão g - sem paredes: a inversão falha ->", erro)

# ---------------- GRÁFICO ----------------
plt.imshow(C*1e3)
plt.colorbar(label="C_ij [mm/N]")
plt.xticks(range(5), range(1, 6)); plt.yticks(range(5), range(1, 6))
plt.xlabel("nó j (força unitária)"); plt.ylabel("nó i (deslocamento)")
plt.title("C = K⁻¹")
plt.show()
