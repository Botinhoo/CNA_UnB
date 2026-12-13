
import math
import numpy as np
np.set_printoptions(linewidth=150)

# ---------------- DADOS ----------------
configs = {"A (afastadas)": (15.0, 65.0),       # (theta1, theta2) em graus
           "B (próximas)": (10.0, 10.1),
           "C (quase paralelas)": (0.01, 0.02)}
phi = 45.0                                     # barra 4 [graus]
F_ref2 = np.array([100.0, -80.0])              # esforços de referência [N]
F_ref5 = np.array([100.0, -80.0, 20.0, 35.0, 15.0])
dp = 0.01                                      # perturbação [N]


def A2(t1, t2):
    t1, t2 = math.radians(t1), math.radians(t2)
    return np.array([[math.sin(t1), math.sin(t2)],
                     [math.cos(t1), math.cos(t2)]])


def A5(t1, t2):
    t1, t2, p = math.radians(t1), math.radians(t2), math.radians(phi)
    return np.array([[math.sin(t1), math.sin(t2), 1, 0, 0],
                     [math.cos(t1), math.cos(t2), 0, 0, 0],
                     [0, 0, -1, math.cos(p), 0],
                     [0, 0, 0, -math.sin(p), -1],
                     [0, 0, 0, 0, 1]], dtype=float)


# ---------------- MÉTODO ----------------
def arred(v, alg):
    """Arredonda v para 'alg' algarismos significativos (None = não arredonda)."""
    return v if alg is None else float(f"{v:.{alg}g}")


def gauss(A, b, pivotear=True, alg=None, mostrar=False):
    """Eliminação gaussiana (com ou sem pivoteamento parcial).
    Retorna x, lista de trocas e número de FLOPs."""
    A, b = A.astype(float).copy(), b.astype(float).copy()
    n = len(b)
    trocas, flops = [], 0
    for k in range(n - 1):
        if pivotear:                                  # maior |a_ik| vai para a linha k
            p = k + int(np.argmax(abs(A[k:, k])))
            if p != k:
                A[[k, p]] = A[[p, k]]
                b[[k, p]] = b[[p, k]]
                trocas.append((k + 1, p + 1))
        for i in range(k + 1, n):
            m = arred(A[i, k] / A[k, k], alg); flops += 1
            for j in range(k + 1, n):
                A[i, j] = arred(A[i, j] - arred(m * A[k, j], alg), alg); flops += 2
            b[i] = arred(b[i] - arred(m * b[k], alg), alg); flops += 2
            A[i, k] = 0.0
        if mostrar:
            print(f"  etapa k = {k+1}:")
            print(np.column_stack([A, b]).round(6))
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, n):
            s = arred(s - arred(A[i, j] * x[j], alg), alg); flops += 2
        x[i] = arred(s / A[i, i], alg); flops += 1
    return x, trocas, flops


def inversa(A):
    n = len(A)
    return np.column_stack([gauss(A, np.eye(n)[:, j])[0] for j in range(n)])


def cond_inf(A):
    """cond(A) = ||A||inf ||A^-1||inf (norma inf = maior soma de linha)."""
    return max(abs(A).sum(axis=1)) * max(abs(inversa(A)).sum(axis=1))


# ---------------- PARTE 1: sistema 2x2 ----------------
print("PARTE 1 - 2 barras: determinante e sensibilidade")
print(f"{'config':>20} {'|det|':>10} {'dF1(py)':>11} {'dF2(py)':>11} "
      f"{'dF1(px)':>11} {'dF2(px)':>11} {'cond_inf':>11}")
for nome, (t1, t2) in configs.items():
    A = A2(t1, t2)
    p = -A @ F_ref2                    # cargas que geram F_ref
    F, _, _ = gauss(A, -p)
    linha = f"{nome:>20} {abs(math.sin(math.radians(t1 - t2))):10.3e} "
    for i in (1, 0):                   # perturba p_y (pedido) e depois p_x
        p_pert = p.copy(); p_pert[i] += dp
        dF = gauss(A, -p_pert)[0] - F
        linha += f"{dF[0]:11.3e} {dF[1]:11.3e} "
    print(linha + f"{cond_inf(A):11.3e}")

print("\nDeterminante depende da escala, condicionamento não (config C):")
for fator, un in ((1, "N"), (1000, "mN")):
    A = fator * A2(*configs["C (quase paralelas)"])
    print(f"  {un:>2}: det = {A[0,0]*A[1,1] - A[0,1]*A[1,0]:.4e}   cond = {cond_inf(A):.4e}")

# ---------------- PARTES 2 a 4: sistema 5x5 ----------------
for nome in ("A (afastadas)", "C (quase paralelas)"):
    A = A5(*configs[nome])
    b = A @ F_ref5
    print(f"\nPARTES 2-4 - 5x5, configuração {nome}")
    for piv in (False, True):
        x, trocas, _ = gauss(A, b, pivotear=piv, mostrar=piv)
        print(f"  {'pivoteamento' if piv else 'ingênua':>12}: F = {np.round(x, 8)}")
        print(f"      erro = {max(abs(x - F_ref5)):.3e}   resíduo = {max(abs(A @ x - b)):.3e}"
              + (f"   trocas = {trocas}" if piv else ""))

# ---------------- ITEM 7: precisão reduzida ----------------
A = A5(*configs["C (quase paralelas)"])
b = A @ F_ref5
print("\nITEM 7 - Config C com aritmética de poucos algarismos")
print(f"{'alg':>4} {'método':>13} {'||F-Fref||':>12} {'||r||':>12}")
for alg in (4, 6, 8, 10):
    for piv in (False, True):
        x = gauss(A, b, pivotear=piv, alg=alg)[0]
        print(f"{alg:4d} {'pivoteamento' if piv else 'ingênua':>13} "
              f"{max(abs(x - F_ref5)):12.4e} {max(abs(A @ x - b)):12.4e}")

# ---------------- ITEM 8: sensibilidade do 5x5 ----------------
print("\nITEM 8 - +0.01 N em b2 (pedido) e em b1 (complemento)")
for nome in ("A (afastadas)", "C (quase paralelas)"):
    A = A5(*configs[nome])
    b = A @ F_ref5
    for i in (1, 0):
        b_pert = b.copy(); b_pert[i] += dp
        dF = gauss(A, b_pert)[0] - gauss(A, b)[0]
        print(f"  {nome}, b{i+1}: ||dF|| = {max(abs(dF)):.4e}  amplificação = "
              f"{max(abs(dF))/dp:.4e}  cond = {cond_inf(A):.4e}")

# ---------------- ITEM 9: FLOPs ----------------
A = A5(*configs["C (quase paralelas)"])
b = A @ F_ref5
print("\nITEM 9 - FLOPs (n = 5)")
print(f"  ingênua      : {gauss(A, b, pivotear=False)[2]}")
print(f"  pivoteamento : {gauss(A, b, pivotear=True)[2]}  (trocar linhas não conta)")
