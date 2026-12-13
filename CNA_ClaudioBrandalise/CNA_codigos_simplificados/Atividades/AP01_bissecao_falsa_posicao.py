
import numpy as np
import matplotlib.pyplot as plt

# ---------------- DADOS ----------------
S = 0.0002        # inclinação do canal [-]
B = 20.0          # largura [m]
n = 0.03          # rugosidade de Manning
Q = 5.0           # vazão [m3/s]
xl, xu = 0.5, 1.0 # intervalo inicial [m]
tol = 1e-6        # parada: |f(xr)| < tol
max_iter = 100


def f(H):
    return (S**0.5 / n) * (B*H)**(5/3) / (B + 2*H)**(2/3) - Q


# ---------------- MÉTODOS ----------------
def bissecao(f, xl, xu, tol, max_iter):
    erros = []
    print(f"{'k':>3} {'xl':>12} {'xu':>12} {'xr':>12} {'f(xr)':>12}")
    for k in range(1, max_iter + 1):
        xr = (xl + xu) / 2
        fr = f(xr)
        erros.append(abs(fr))
        print(f"{k:3d} {xl:12.8f} {xu:12.8f} {xr:12.8f} {fr:12.3e}")
        if abs(fr) < tol:
            break
        if f(xl) * fr < 0:
            xu = xr
        else:
            xl = xr
    return xr, erros


def falsa_posicao(f, xl, xu, tol, max_iter):
    erros = []
    print(f"{'k':>3} {'xl':>12} {'xu':>12} {'xr':>12} {'f(xr)':>12}")
    for k in range(1, max_iter + 1):
        xr = xu - f(xu) * (xl - xu) / (f(xl) - f(xu))
        fr = f(xr)
        erros.append(abs(fr))
        print(f"{k:3d} {xl:12.8f} {xu:12.8f} {xr:12.8f} {fr:12.3e}")
        if abs(fr) < tol:
            break
        if f(xl) * fr < 0:
            xu = xr
        else:
            xl = xr
    return xr, erros


# ---------------- SOLUÇÃO ----------------
print(f"f({xl}) = {f(xl):.6f}   f({xu}) = {f(xu):.6f}  -> produto < 0, há raiz\n")

print("BISSEÇÃO")
H_bis, e_bis = bissecao(f, xl, xu, tol, max_iter)
print(f"H = {H_bis:.6f} m em {len(e_bis)} iterações\n")

print("FALSA POSIÇÃO")
H_fp, e_fp = falsa_posicao(f, xl, xu, tol, max_iter)
print(f"H = {H_fp:.6f} m em {len(e_fp)} iterações\n")

# velocidade média U = Q/(B H)
print(f"U (bisseção)      = {Q/(B*H_bis):.6f} m/s")
print(f"U (falsa posição) = {Q/(B*H_fp):.6f} m/s")
print(f"|H_bis - H_fp|    = {abs(H_bis - H_fp):.2e} m")

# ---------------- GRÁFICOS ----------------
H = np.linspace(0.05, 1.5, 300)
plt.figure()
plt.plot(H, f(H))
plt.axhline(0, color="k")
plt.plot(H_fp, 0, "o", label=f"H = {H_fp:.4f} m")
plt.xlabel("H [m]"); plt.ylabel("f(H) [m³/s]"); plt.legend(); plt.grid()

plt.figure()
plt.semilogy(range(1, len(e_bis) + 1), e_bis, "o-", label="bisseção")
plt.semilogy(range(1, len(e_fp) + 1), e_fp, "s-", label="falsa posição")
plt.xlabel("iteração"); plt.ylabel("|f(Hr)|"); plt.legend(); plt.grid()
plt.show()
