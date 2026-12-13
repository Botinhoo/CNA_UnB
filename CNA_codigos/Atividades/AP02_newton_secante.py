
import numpy as np
import matplotlib.pyplot as plt

# ---------------- DADOS ----------------
A = 0.01          # área [m2]
h = 10.0          # convecção [W/(m2 K)]
eps = 0.8         # emissividade
Tinf = 300.0      # ambiente [K]
P = 20.0          # potência [W]
sigma = 5.67e-8   # Stefan-Boltzmann
tol = 1e-6        # parada: |T(k+1) - T(k)| < tol
max_iter = 50


def f(T):
    return h*A*(T - Tinf) + eps*sigma*A*(T**4 - Tinf**4) - P


def df(T):
    return h*A + 4*eps*sigma*A*T**3


# ---------------- MÉTODOS ----------------
def newton(f, df, x, tol, max_iter):
    erros = []
    print(f"{'k':>3} {'x_k':>16} {'f(x_k)':>12} {'x_k+1':>16} {'erro':>10}")
    for k in range(1, max_iter + 1):
        x_novo = x - f(x) / df(x)
        erro = abs(x_novo - x)
        erros.append(erro)
        print(f"{k:3d} {x:16.10f} {f(x):12.3e} {x_novo:16.10f} {erro:10.2e}")
        x = x_novo
        if erro < tol:
            break
    return x, erros


def secante(f, x0, x1, tol, max_iter):
    erros = []
    print(f"{'k':>3} {'x_k':>16} {'f(x_k)':>12} {'x_k+1':>16} {'erro':>10}")
    for k in range(1, max_iter + 1):
        x2 = x1 - f(x1) * (x1 - x0) / (f(x1) - f(x0))
        erro = abs(x2 - x1)
        erros.append(erro)
        print(f"{k:3d} {x1:16.10f} {f(x1):12.3e} {x2:16.10f} {erro:10.2e}")
        x0, x1 = x1, x2
        if erro < tol:
            break
    return x1, erros


# ---------------- SOLUÇÃO ----------------
print("Tabela 1:  T  ->  f(T)")
for T in (350, 375, 400, 425, 450, 475, 500):
    print(f"  {T}  {f(T):10.5f}")

print("\nNEWTON-RAPHSON (T0 = 350 K)")
T_nr, e_nr = newton(f, df, 350.0, tol, max_iter)
print(f"T = {T_nr:.6f} K em {len(e_nr)} iterações")

print("\nSECANTE (T0 = 400 K, T1 = 425 K)")
T_sec, e_sec = secante(f, 400.0, 425.0, tol, max_iter)
print(f"T = {T_sec:.6f} K em {len(e_sec)} iterações")

print(f"\n|T_newton - T_secante| = {abs(T_nr - T_sec):.2e} K")
conv = h*A*(T_nr - Tinf)
rad = eps*sigma*A*(T_nr**4 - Tinf**4)
print(f"Balanço: convecção {conv:.4f} W + radiação {rad:.4f} W = {conv + rad:.4f} W (P = {P} W)")

# ---------------- GRÁFICOS ----------------
T = np.linspace(300, 500, 300)
plt.figure()
plt.plot(T, f(T))
plt.axhline(0, color="k")
plt.plot(T_nr, 0, "o", label=f"T = {T_nr:.3f} K")
plt.xlabel("T [K]"); plt.ylabel("f(T) [W]"); plt.legend(); plt.grid()

plt.figure()
plt.semilogy(range(1, len(e_nr) + 1), e_nr, "o-", label="Newton")
plt.semilogy(range(1, len(e_sec) + 1), e_sec, "s-", label="Secante")
plt.xlabel("iteração"); plt.ylabel("|T(k+1) - T(k)| [K]"); plt.legend(); plt.grid()
plt.show()
