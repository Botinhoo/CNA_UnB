
import cmath
import numpy as np
import matplotlib.pyplot as plt

# ---------------- DADOS ----------------
b = 4.0       # largura de fundo [m]
z = 1.5       # talude z:1
g = 9.81      # gravidade [m/s2]
Q = 20.0      # vazão do teste [m3/s]
tol = 1e-8    # parada: |H3 - H2| < tol
max_iter = 100


def f(H, Q=Q):
    return (g*z**3*H**6 + 3*g*b*z**2*H**5 + 3*g*b**2*z*H**4 + g*b**3*H**3
            - 2*Q**2*z*H - Q**2*b)


def froude2(H, Q):
    A = b*H + z*H**2          # área molhada
    T = b + 2*z*H             # largura da superfície
    return Q**2 * T / (g * A**3)


# ---------------- MÉTODO ----------------
def muller(f, x0, x1, x2, tol, max_iter, mostrar=True):
    if mostrar:
        print(f"{'k':>3} {'x0':>12} {'x1':>12} {'x2':>12} {'x3':>14} {'erro':>10}")
    for k in range(1, max_iter + 1):
        h0, h1 = x1 - x0, x2 - x1
        d0 = (f(x1) - f(x0)) / h0
        d1 = (f(x2) - f(x1)) / h1
        a = (d1 - d0) / (h1 + h0)
        bb = a*h1 + d1
        c = f(x2)
        D = cmath.sqrt(bb**2 - 4*a*c)                    # pode ser complexo
        E = bb + D if abs(bb + D) > abs(bb - D) else bb - D
        x3 = x2 - 2*c/E
        if abs(x3.imag) < 1e-14:                         # raiz real
            x3 = x3.real
        erro = abs(x3 - x2)
        if mostrar:
            print(f"{k:3d} {x0.real:12.8f} {x1.real:12.8f} {x2.real:12.8f} {x3.real:14.10f} {erro:10.2e}")
        x0, x1, x2 = x1, x2, x3
        if erro < tol:
            break
    return x3, k


# ---------------- SOLUÇÃO ----------------
print(f"Polinômio (Q = {Q}): {g*z**3:.5f} H^6 + {3*g*b*z**2:.2f} H^5 + {3*g*b**2*z:.2f} H^4 "
      f"+ {g*b**3:.2f} H^3 - {2*Q**2*z:.0f} H - {Q**2*b:.0f}\n")

print("MÜLLER com (H0, H1, H2) = (0.5, 1.0, 1.5)")
Hc, it = muller(f, 0.5, 1.0, 1.5, tol, max_iter)
print(f"Hc = {Hc:.8f} m em {it} iterações")
print(f"Verificação: Fr^2 = {froude2(Hc, Q):.12f}  (deve ser 1)\n")

print("Outros pontos iniciais:")
for chute in ((0.5, 1.0, 1.5), (0.1, 0.2, 0.3), (2.0, 3.0, 4.0), (-3.0, -2.5, -2.0)):
    raiz, it = muller(f, *chute, tol, max_iter, mostrar=False)
    print(f"  {chute} -> raiz = {raiz:.8f}  ({it} it.)")

print("\nVarredura de vazões:")
print(f"{'Q':>5} {'Hc [m]':>12} {'Fr':>10}")
vazoes = [5, 10, 15, 20, 25, 30, 35, 40]
Hcs = []
for Qi in vazoes:
    H, _ = muller(lambda H: f(H, Qi), 0.5, 1.0, 1.5, tol, max_iter, mostrar=False)
    Hcs.append(H)
    print(f"{Qi:5d} {H:12.8f} {froude2(H, Qi)**0.5:10.6f}")

# ---------------- GRÁFICOS ----------------
plt.figure()
plt.plot(vazoes, Hcs, "o-")
plt.xlabel("Q [m³/s]"); plt.ylabel("Hc [m]"); plt.grid()

H = np.linspace(0, 2.5, 300)
plt.figure()
plt.plot(H, f(H))
plt.axhline(0, color="k")
plt.plot(Hc, 0, "o", label=f"Hc = {Hc:.4f} m")
plt.xlabel("H [m]"); plt.ylabel("f(H)"); plt.legend(); plt.grid()
plt.show()
