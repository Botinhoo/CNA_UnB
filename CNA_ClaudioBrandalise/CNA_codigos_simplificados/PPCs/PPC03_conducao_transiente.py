
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

np.set_printoptions(linewidth=150, precision=5, suppress=True)


# ---------------- THOMAS ----------------
def thomas(e, f, g, r):
    """e = subdiagonal, f = diagonal, g = superdiagonal, r = lado direito."""
    e, f, r = e.copy(), f.copy(), r.copy()
    n = len(f)
    for k in range(1, n):                 # decomposição
        e[k] = e[k] / f[k-1]
        f[k] = f[k] - e[k]*g[k-1]
    for k in range(1, n):                 # substituição progressiva
        r[k] = r[k] - e[k]*r[k-1]
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for k in range(n - 2, -1, -1):        # substituição regressiva
        x[k] = (r[k] - g[k]*x[k+1]) / f[k]
    return x


# ---------------- DIFERENÇAS FINITAS ----------------
def matriz(n, Fo, Bi_m, beta):
    """Vetores e, f, g da matriz (constante no tempo). Bi_m = h dx / k."""
    w = 1 - beta                                   # peso do instante p+1
    e = np.full(n, -Fo*w); f = np.full(n, 1 + 2*Fo*w); g = np.full(n, -Fo*w)
    e[0] = g[-1] = 0
    g[0] = -2*Fo*w                                 # x = 0: simetria (nó fantasma)
    e[-1] = -2*Fo*w                                # x = L: convecção
    f[-1] = 1 + 2*Fo*w + 2*Fo*w*Bi_m
    return e, f, g


def conducao(L, n, alfa, k, dt, n_passos, T0, h, Tinf, q=0.0, beta=0.0, salvar_a_cada=1):
    dx = L / (n - 1)
    x = np.linspace(0, L, n)
    Fo = alfa*dt/dx**2
    A = q*alfa*dt/k
    Bi_m = h*dx/k
    e, f, g = matriz(n, Fo, Bi_m, beta)
    T = np.full(n, float(T0)) if np.ndim(T0) == 0 else np.array(T0, float)
    ts, Ts = [0.0], [T.copy()]
    for p in range(1, n_passos + 1):
        r = np.empty(n)
        r[1:-1] = T[1:-1] + Fo*beta*(T[2:] + T[:-2] - 2*T[1:-1]) + A
        r[0] = T[0] + 2*Fo*beta*(T[1] - T[0]) + A
        r[-1] = (T[-1] + 2*Fo*beta*(T[-2] - T[-1]) + A
                 - 2*Fo*beta*Bi_m*T[-1] + 2*Fo*Bi_m*Tinf)
        T = thomas(e, f, g, r)
        if p % salvar_a_cada == 0 or p == n_passos:
            ts.append(p*dt); Ts.append(T.copy())
    return x, np.array(ts), np.array(Ts)


# ---------------- SOLUÇÃO EXATA (sem geração) ----------------
def autovalores(Bi, n_termos):
    """Raízes de g = lam sin(lam) - Bi cos(lam) por bisseção em [(n-1)pi, (n-1)pi + pi/2]."""
    g = lambda lam: lam*math.sin(lam) - Bi*math.cos(lam)
    lams = []
    for n in range(n_termos):
        a, b = n*math.pi, n*math.pi + math.pi/2
        for _ in range(200):
            m = (a + b)/2
            if g(a)*g(m) <= 0:
                b = m
            else:
                a = m
            if b - a < 1e-13:
                break
        lams.append((a + b)/2)
    return np.array(lams)


def theta_exato(x, Fo, lam):
    Cn = 4*np.sin(lam) / (2*lam + np.sin(2*lam))
    return (Cn * np.cos(np.outer(x, lam)) * np.exp(-lam**2*Fo)).sum(axis=1)


# =================== TAREFA 1: validação adimensional ===================
Bi = 1.0
lam = autovalores(Bi, 200)
n_nos, dFo = 41, 0.0005


def adim(n, dFo, Fo_final, beta=0.0, salvar_a_cada=1):
    """L = alfa = k = 1, h = Bi, Tinf = 0, theta inicial = 1."""
    return conducao(1.0, n, 1.0, 1.0, dFo, int(round(Fo_final/dFo)), 1.0, Bi, 0.0,
                    beta=beta, salvar_a_cada=salvar_a_cada)


def erro_exata(n, dFo, Fo_alvo, beta):
    x, _, th = adim(n, dFo, Fo_alvo, beta, salvar_a_cada=10**9)
    return max(abs(th[-1] - theta_exato(x, Fo_alvo, lam)))


print("TAREFA 1a - Matriz [A] implícita, 7 nós, Fo = 0.5, Bi = 1")
e, f, g = matriz(7, 0.5, Bi/6, 0.0)
print(np.diag(f) + np.diag(e[1:], -1) + np.diag(g[:-1], 1))

print("\nTAREFA 1b - Numérico x exato  (lambda_1..5 =", np.round(lam[:5], 6), ")")
x, Fo, th = adim(n_nos, dFo, 1.0)
plt.figure()
print(f"{'Fo':>5} {'theta(0) num':>13} {'theta(0) exato':>15} {'erro máx':>10}")
for Fo_alvo in (0.05, 0.1, 0.2, 0.5, 1.0):
    i = int(np.argmin(abs(Fo - Fo_alvo)))
    ex = theta_exato(x, Fo_alvo, lam)
    print(f"{Fo_alvo:5.2f} {th[i, 0]:13.8f} {ex[0]:15.8f} {max(abs(th[i] - ex)):10.2e}")
    plt.plot(x, ex, "k-", lw=1)
    plt.plot(x[::4], th[i, ::4], "o", ms=4, label=f"Fo = {Fo_alvo}")
plt.xlabel("x/L"); plt.ylabel("θ"); plt.title("linhas = exata, pontos = numérico")
plt.legend(); plt.grid()

print("\nTAREFA 1c - Convergência em Fo = 0.2")
nos = [6, 11, 21, 41, 81]
ex = [erro_exata(n, 1e-4, 0.2, 0.5) for n in nos]            # erro espacial
print("Malha (Crank-Nicolson, dFo = 1e-4):")
for n, er in zip(nos, ex):
    print(f"  n = {n:3d}  dx = {1/(n-1):.4f}  erro = {er:.3e}")
dFos = [0.02, 0.01, 0.005, 0.0025, 0.00125]
et = {b: [erro_exata(161, d, 0.2, b) for d in dFos] for b in (0.0, 0.5)}   # erro temporal
print("Passo de tempo (161 nós):")
for i, d in enumerate(dFos):
    print(f"  dFo = {d:.5f}  implícito = {et[0.0][i]:.3e}  Crank-Nicolson = {et[0.5][i]:.3e}")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
dxs = [1/(n - 1) for n in nos]
ax1.loglog(dxs, ex, "o-", label="numérico")
ax1.loglog(dxs, [ex[0]*(d/dxs[0])**2 for d in dxs], "k--", label="O(Δx²)")
ax1.set(xlabel="Δx", ylabel="erro", title="Convergência espacial"); ax1.legend()
ax2.loglog(dFos, et[0.0], "o-", label="implícito")
ax2.loglog(dFos, et[0.5], "s-", label="Crank-Nicolson")
ax2.loglog(dFos, [et[0.0][-1]*d/dFos[-1] for d in dFos], "k--", label="O(Δt)")
ax2.loglog(dFos, [et[0.5][-1]*(d/dFos[-1])**2 for d in dFos], "k:", label="O(Δt²)")
ax2.set(xlabel="ΔFo", ylabel="erro", title="Convergência temporal"); ax2.legend()

print("\nTAREFA 1d - Estabilidade (21 nós, até Fo = 0.2)")
for beta, Fo_dt in ((1.0, 0.4), (1.0, 0.6), (0.0, 0.6), (0.0, 5.0)):
    _, _, th = adim(21, Fo_dt*(1/20)**2, 0.2, beta, salvar_a_cada=10**9)
    mx = max(abs(th[-1]))
    print(f"  {'explícito' if beta == 1 else 'implícito':>9}  Fo = {Fo_dt:3.1f}  "
          f"max|theta| = {mx:.4g}  -> {'estável' if mx <= 1 else 'INSTÁVEL'}")

# =================== TAREFAS 2-4: combustível UO2 (PWR) ===================
L = 0.004              # meia-espessura [m]
k = 3.0                # [W/(m K)]
rho, cp = 10970.0, 300.0
h = 30000.0            # [W/(m2 K)]
Tinf = 573.15          # fluido [K]
T_ini = 573.15         # [K]
q = 3.0e8              # geração [W/m3]
t_final = 120.0        # [s]
alfa = k/(rho*cp)
dt = dFo*L**2/alfa     # mesmo dFo validado
n_passos = int(round(t_final/dt))
print(f"\nTAREFA 4 - alfa = {alfa:.4e} m2/s, Bi = {h*L/k:.1f}, dt = {dt:.4e} s, {n_passos} passos")

# limite q -> 0 (partindo de 1000 K): deve dar o mesmo que sem geração
_, _, Ta = conducao(L, n_nos, alfa, k, dt, int(round(20/dt)), 1000.0, h, Tinf, 0.0, salvar_a_cada=10**9)
_, _, Tb = conducao(L, n_nos, alfa, k, dt, int(round(20/dt)), 1000.0, h, Tinf, 1e-3, salvar_a_cada=10**9)
print(f"TAREFA 2a - max|T(q=1e-3) - T(q=0)| em t = 20 s: {max(abs(Ta[-1] - Tb[-1])):.2e} K")

x, t, T = conducao(L, n_nos, alfa, k, dt, n_passos, T_ini, h, Tinf, q,
                   salvar_a_cada=max(1, n_passos//600))
T_perm = Tinf + q*L/h + q*(L**2 - x**2)/(2*k)        # regime permanente analítico
print(f"TAREFA 2b - permanente analítico: T(0) = {T_perm[0]:.2f} K, T(L) = {T_perm[-1]:.2f} K")
print(f"            numérico em t = {t[-1]:.0f} s: T(0) = {T[-1, 0]:.2f} K, T(L) = {T[-1, -1]:.2f} K,"
      f" max|T - T_perm| = {max(abs(T[-1] - T_perm)):.2e} K")
print(f"{'t [s]':>6} {'T centro':>10} {'T superf.':>10}")
instantes = [1, 2, 5, 10, 20, 40, 120]
for ts in instantes:
    i = int(np.argmin(abs(t - ts)))
    print(f"{ts:6d} {T[i, 0]:10.2f} {T[i, -1]:10.2f}")

# ---------------- TAREFA 3: visualizações ----------------
plt.figure()
for ts in instantes:
    plt.plot(x*1000, T[int(np.argmin(abs(t - ts)))], label=f"t = {ts} s")
plt.plot(x*1000, T_perm, "k--", label="permanente")
plt.xlabel("x [mm]"); plt.ylabel("T [K]"); plt.legend(fontsize=8); plt.grid()

plt.figure()
plt.pcolormesh(x*1000, t, T, shading="auto", cmap="inferno")
plt.colorbar(label="T [K]"); plt.ylim(0, 40)
plt.xlabel("x [mm]"); plt.ylabel("t [s]"); plt.title("T(x, t)")

plt.figure()
plt.plot(t, T[:, 0], label="centro"); plt.plot(t, T[:, -1], label="superfície")
plt.axhline(T_perm[0], color="k", ls="--")
plt.xlabel("t [s]"); plt.ylabel("T [K]"); plt.legend(); plt.grid()

fig, ax = plt.subplots()
linha, = ax.plot(x*1000, T[0])
ax.plot(x*1000, T_perm, "k--")
ax.set(ylim=(Tinf - 20, T_perm[0] + 50), xlabel="x [mm]", ylabel="T [K]")
quadros = [i for i in range(len(t)) if t[i] <= 40][::4]
anim = FuncAnimation(fig, lambda i: (linha.set_ydata(T[i]), ax.set_title(f"t = {t[i]:.1f} s")),
                     frames=quadros, interval=80)
plt.show()
