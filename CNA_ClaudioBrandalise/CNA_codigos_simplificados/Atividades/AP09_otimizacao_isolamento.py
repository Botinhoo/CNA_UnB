
import math
import numpy as np
import matplotlib.pyplot as plt

# ---------------- DADOS ----------------
r1 = 0.040        # raio do tubo [m]
L = 20.0          # comprimento [m]
Ti = 180.0        # [°C]
Tinf = 40.0       # [°C]
k = 0.045         # isolante [W/(m K)]
h = 12.0          # convecção [W/(m2 K)]
t = 30000.0       # tempo de operação [h]
pE = 0.70         # energia [R$/kWh]
cI = 9000.0       # isolante [R$/m3]
a, b = 0.0, 0.12  # intervalo [m]
tol = 1e-6
max_iter = 200


def q(e):
    r2 = r1 + e
    return (Ti - Tinf) / (math.log(r2/r1)/(2*math.pi*k) + 1/(2*math.pi*h*r2))


def C_E(e, preco=pE):
    return preco * L * q(e) * t / 1000


def C_I(e):
    return cI * math.pi * L * ((r1 + e)**2 - r1**2)


def C(e, preco=pE):
    return C_E(e, preco) + C_I(e)


def contar(f):
    """Embrulha f e conta quantas vezes ela foi avaliada (g.n)."""
    def g(x):
        g.n += 1
        return f(x)
    g.n = 0
    return g


# ---------------- MÉTODOS ----------------
tau = (math.sqrt(5) - 1) / 2      # 0.618...


def razao_aurea(f, a, b, tol, max_iter):
    x1, x2 = b - tau*(b - a), a + tau*(b - a)
    f1, f2 = f(x1), f(x2)
    k = 0
    while b - a > tol and k < max_iter:
        k += 1
        if f1 > f2:                       # mínimo não está em [a, x1]
            a, x1, f1 = x1, x2, f2
            x2 = a + tau*(b - a); f2 = f(x2)
        else:                             # mínimo não está em [x2, b]
            b, x2, f2 = x2, x1, f1
            x1 = b - tau*(b - a); f1 = f(x1)
    return (a + b) / 2, k


def interp_quadratica(f, x1, x2, x3, tol, max_iter, mostrar=True):
    f1, f2, f3 = f(x1), f(x2), f(x3)
    if mostrar:
        print(f"{'k':>3} {'x1':>12} {'x2':>12} {'x3':>12} {'x_novo':>12}  passo")
    k = 0
    while x3 - x1 >= tol and k < max_iter:
        k += 1
        d1 = (f2 - f1) / (x2 - x1)                  # parábola por diferenças divididas
        A = ((f3 - f2)/(x3 - x2) - d1) / (x3 - x1)
        B = d1 - A*(x1 + x2)
        passo = "parabólico"
        if A <= 1e-14 * max(abs(f1), abs(f2), abs(f3), 1):    # parábola sem mínimo
            passo = "áureo"
        else:
            x_novo = -B / (2*A)                     # vértice da parábola
            if not x1 < x_novo < x3 or min(abs(x_novo - x1), abs(x_novo - x2),
                                           abs(x_novo - x3)) < tol/2:
                passo = "áureo"
        if passo == "áureo":                        # proteção: passo da razão áurea
            if x3 - x2 > x2 - x1:
                x_novo = x2 + (1 - tau)*(x3 - x2)
            else:
                x_novo = x2 - (1 - tau)*(x2 - x1)
        f_novo = f(x_novo)
        if x_novo < x2:
            if f_novo < f2:
                x3, f3, x2, f2 = x2, f2, x_novo, f_novo
            else:
                x1, f1 = x_novo, f_novo
        else:
            if f_novo < f2:
                x1, f1, x2, f2 = x2, f2, x_novo, f_novo
            else:
                x3, f3 = x_novo, f_novo
        if mostrar:
            print(f"{k:3d} {x1:12.8f} {x2:12.8f} {x3:12.8f} {x_novo:12.8f}  {passo}")
    return x2, k


# ---------------- PARTE 1: exploração ----------------
print(f"{'e [m]':>6} {'q [W/m]':>9} {'C_E':>10} {'C_I':>10} {'C':>10}")
for e in np.arange(0, 0.1201, 0.02):
    print(f"{e:6.2f} {q(e):9.3f} {C_E(e):10.2f} {C_I(e):10.2f} {C(e):10.2f}")

# ---------------- PARTES 2 e 3 ----------------
Ca = contar(C)
e_au, it_au = razao_aurea(Ca, a, b, tol, max_iter)
print(f"\nRAZÃO ÁUREA: e = {e_au:.8f} m, C = {C(e_au):.4f} R$, {it_au} it., {Ca.n} avaliações")

print("\nINTERPOLAÇÃO QUADRÁTICA (0.04, 0.07, 0.11)")
Cq = contar(C)
e_q, it_q = interp_quadratica(Cq, 0.04, 0.07, 0.11, tol, max_iter)
print(f"e = {e_q:.8f} m, C = {C(e_q):.4f} R$, {it_q} it., {Cq.n} avaliações")

print("\nOutras triplas iniciais:")
for tripla in ((0.04, 0.07, 0.11), (0.01, 0.05, 0.12), (0.03, 0.06, 0.09)):
    Ct = contar(C)
    e_t, it_t = interp_quadratica(Ct, *tripla, tol, max_iter, mostrar=False)
    print(f"  {tripla} -> e = {e_t:.8f} m  ({it_t} it., {Ct.n} avaliações)")

# ---------------- PARTE 4: preço da energia ----------------
print(f"\n{'pE':>5} {'e ótima [m]':>12} {'C total':>10}")
precos, e_otimas = [0.35, 0.70, 1.05, 1.40], []
for p in precos:
    e_p, _ = razao_aurea(lambda e: C(e, p), a, b, tol, max_iter)
    e_otimas.append(e_p)
    print(f"{p:5.2f} {e_p:12.6f} {C(e_p, p):10.2f}")

# ---------------- PARTE 5: raio crítico ----------------
print(f"\nRaio crítico r_c = k/h = {1000*k/h:.2f} mm < r1 = {1000*r1:.0f} mm"
      " -> qualquer isolante reduz a perda")

# ---------------- GRÁFICOS ----------------
e = np.linspace(a, b, 300)
plt.figure()
plt.plot(e*1000, [C_E(x) for x in e], label="C_E (energia)")
plt.plot(e*1000, [C_I(x) for x in e], label="C_I (isolante)")
plt.plot(e*1000, [C(x) for x in e], "k", label="C total")
plt.plot(e_au*1000, C(e_au), "o", label=f"ótimo e = {e_au*1000:.1f} mm")
plt.xlabel("e [mm]"); plt.ylabel("custo [R$]"); plt.legend(); plt.grid()

plt.figure()
plt.plot(precos, np.array(e_otimas)*1000, "o-")
plt.xlabel("pE [R$/kWh]"); plt.ylabel("e ótima [mm]"); plt.grid()
plt.show()
