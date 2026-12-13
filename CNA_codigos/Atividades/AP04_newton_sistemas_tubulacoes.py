
import math
import numpy as np

# ---------------- DADOS ----------------
Q = 0.050                                   # vazão total [m3/s]
g = 9.81
L1, D1, f1, K1 = 30.0, 0.10, 0.020, 1.5     # ramo 1
L2, D2, f2, K2, Kv = 20.0, 0.08, 0.022, 1.0, 8.0   # ramo 2 (com válvula)
tol = 1e-8
max_iter = 50

R1 = (f1*L1/D1 + K1) * 8 / (g * math.pi**2 * D1**4)
R2 = (f2*L2/D2 + K2 + Kv) * 8 / (g * math.pi**2 * D2**4)


def F(x):
    Q1, Q2 = x
    return np.array([Q1 + Q2 - Q, R1*Q1**2 - R2*Q2**2])


def J(x):
    Q1, Q2 = x
    return np.array([[1.0, 1.0], [2*R1*Q1, -2*R2*Q2]])


# ---------------- MÉTODO ----------------
def newton_2x2(F, J, x, tol, max_iter, mostrar=True):
    x = np.array(x, dtype=float)
    if mostrar:
        print(f"{'k':>3} {'Q1':>14} {'Q2':>14} {'dQ1':>11} {'dQ2':>11}")
    for k in range(1, max_iter + 1):
        (a, b), (c, d) = J(x)
        r1, r2 = -F(x)
        det = a*d - b*c                    # Cramer
        dx = np.array([(r1*d - b*r2) / det, (a*r2 - r1*c) / det])
        x = x + dx
        if mostrar:
            print(f"{k:3d} {x[0]:14.10f} {x[1]:14.10f} {dx[0]:11.2e} {dx[1]:11.2e}")
        if max(abs(dx)) < tol:
            break
    return x, k


# ---------------- SOLUÇÃO ----------------
print(f"R1 = {R1:.4f} s2/m5    R2 = {R2:.4f} s2/m5\n")
x, it = newton_2x2(F, J, [0.030, 0.020], tol, max_iter)
Q1, Q2 = x
print(f"\nQ1 = {Q1:.8f} m3/s ({100*Q1/Q:.2f} %)   Q2 = {Q2:.8f} m3/s ({100*Q2/Q:.2f} %)   [{it} it.]")

print("\nVerificação:")
print(f"U1 = {4*Q1/(math.pi*D1**2):.4f} m/s   U2 = {4*Q2/(math.pi*D2**2):.4f} m/s")
print(f"Q1 + Q2 = {Q1 + Q2:.10f}")
print(f"hL1 = {R1*Q1**2:.8f} m   hL2 = {R2*Q2**2:.8f} m")
Q1_exato = Q * math.sqrt(R2) / (math.sqrt(R1) + math.sqrt(R2))
print(f"Q1 analítico = {Q1_exato:.10f}  -> erro = {abs(Q1 - Q1_exato):.1e}")

print("\nOutros chutes:")
for chute in ([0.030, 0.020], [0.010, 0.040], [0.100, 0.100], [0.001, 0.001], [0.080, -0.030]):
    x, it = newton_2x2(F, J, chute, tol, max_iter, mostrar=False)
    print(f"  {chute} -> Q1 = {x[0]:.8f}, Q2 = {x[1]:.8f}  ({it} it.)")
