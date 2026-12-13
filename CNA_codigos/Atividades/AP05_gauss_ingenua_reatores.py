
import numpy as np
np.set_printoptions(linewidth=150)

# ---------------- DADOS ----------------
# vazões Qij [m3/min] (0 = alimentação externa)
Q01, Q03, Q12, Q15, Q23, Q24, Q25 = 5.0, 8.0, 3.0, 3.0, 1.0, 1.0, 1.0
Q31, Q34, Q44, Q54, Q55 = 1.0, 8.0, 11.0, 2.0, 2.0
c01, c03 = 10.0, 20.0   # concentrações de entrada [mg/m3]

A = np.array([
    [Q12 + Q15, 0, -Q31, 0, 0],
    [-Q12, Q23 + Q24 + Q25, 0, 0, 0],
    [0, -Q23, Q31 + Q34, 0, 0],
    [0, -Q24, -Q34, Q44, -Q54],
    [-Q15, -Q25, 0, 0, Q54 + Q55]], dtype=float)
b = np.array([Q01*c01, 0, Q03*c03, 0, 0], dtype=float)


# ---------------- MÉTODO ----------------
def gauss_ingenua(A, b, mostrar=False):
    A, b = A.copy(), b.copy()             # não altera os originais
    n = len(b)
    md = ss = 0                           # FLOPs: mult/div e soma/sub
    # eliminação progressiva
    for k in range(n - 1):
        if A[k, k] == 0:
            raise ZeroDivisionError(f"pivô nulo na etapa k = {k+1}")
        for i in range(k + 1, n):
            fator = A[i, k] / A[k, k]; md += 1
            for j in range(k + 1, n):
                A[i, j] -= fator * A[k, j]; md += 1; ss += 1
            b[i] -= fator * b[k]; md += 1; ss += 1
            A[i, k] = 0.0
        if mostrar:
            print(f"Após o pivô k = {k+1}:")
            print(np.column_stack([A, b]).round(5))
    # substituição regressiva
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        soma = b[i]
        for j in range(i + 1, n):
            soma -= A[i, j] * x[j]; md += 1; ss += 1
        x[i] = soma / A[i, i]; md += 1
    return x, md, ss


# ---------------- SOLUÇÃO ----------------
print("Matriz aumentada [A | b]:")
print(np.column_stack([A, b]))

m21 = A[1, 0] / A[0, 0]
print(f"\n1a etapa à mão: m21 = {A[1,0]:g}/{A[0,0]:g} = {m21:g}")
print(f"L2 <- L2 - m21 L1 = {A[1] - m21*A[0]} | b2 = {b[1] - m21*b[0]:g}\n")

c, md, ss = gauss_ingenua(A, b, mostrar=True)
print("\nConcentrações [mg/m3]:")
for i, ci in enumerate(c, 1):
    print(f"  c{i} = {ci:.4f}")

r = A @ c - b
print(f"\nResíduo r = A c - b = {r}")
print(f"max|r| = {max(abs(r)):.2e}")

n = len(b)
md_teo = sum(m*(m + 2) for m in range(1, n)) + n + n*(n - 1)//2
ss_teo = sum(m*(m + 1) for m in range(1, n)) + n*(n - 1)//2
print(f"\nFLOPs mult/div: programa = {md}, teoria = {md_teo}")
print(f"FLOPs soma/sub: programa = {ss}, teoria = {ss_teo}")
print(f"Total = {md + ss}   (estimativa 2n^3/3 + n^2 = {2*n**3/3 + n**2:.1f})")

print("\nLimitação: trocando as equações 1 e 3 (pivô a11 = 0):")
ordem = [2, 1, 0, 3, 4]
try:
    gauss_ingenua(A[ordem], b[ordem])
except ZeroDivisionError as erro:
    print("  Erro:", erro)
