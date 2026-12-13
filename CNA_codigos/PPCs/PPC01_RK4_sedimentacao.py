
import math
import numpy as np
import matplotlib.pyplot as plt

# ---------------- DADOS ----------------
v0 = 0.0
h = 0.01
t_final = 30.0
St_lista = [0.1, 0.5, 1.0, 2.0, 5.0]
h_lista = [0.8, 0.4, 0.2, 0.1, 0.05, 0.025]
Re_lista = [0.1, 0.25, 0.5, 1.0]


# ---------------- MÉTODO ----------------
def rk4(f, t0, y0, h, n):
    t = t0 + h*np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h/2, y[i] + k1*h/2)
        k3 = f(t[i] + h/2, y[i] + k2*h/2)
        k4 = f(t[i] + h, y[i] + k3*h)
        y[i+1] = y[i] + (k1 + 2*k2 + 2*k3 + k4)*h/6
    return t, y


# ---------------- MODELO ----------------
def resolver(St, Re, h, t_final):
    f = lambda t, v: (1 - v - 0.375*Re*v**2) / St
    return rk4(f, 0.0, v0, h, int(round(t_final/h)))


def v_stokes(t, St):
    return 1 - np.exp(-t/St)


def v_terminal(Re):
    return (-1 + math.sqrt(1 + 1.5*Re)) / (0.75*Re)


def v_riccati(t, St, Re):
    vt = v_terminal(Re)
    Q = 3*Re/(8*St)
    P = -0.75*(Re/St)*vt - 1/St
    return vt + 1/(Q/P + (-1/vt - Q/P)*np.exp(-P*t))


def rmse(a, b):
    return np.sqrt(np.mean((a - b)**2))


# ---------------- TAREFA 1: Re -> 0, vários St ----------------
print(f"TAREFA 1 - Re -> 0 (h = {h})")
print(f"{'St':>5} {'RMSE':>10} {'erro máx':>10}")
plt.figure()
for St in St_lista:
    t, v = resolver(St, 0.0, h, t_final)
    ve = v_stokes(t, St)
    print(f"{St:5.1f} {rmse(v, ve):10.2e} {max(abs(v - ve)):10.2e}")
    plt.plot(t, v, label=f"St = {St}")
    plt.plot(t[::150], ve[::150], "k.", ms=3)
plt.xlim(0, 15); plt.xlabel("t*"); plt.ylabel("v*"); plt.legend(); plt.grid()
plt.title("RK4 (linhas) x exata (pontos)")

# ---------------- TAREFA 2: refinamento de h ----------------
print("\nTAREFA 2 - Refinamento de h (St = 1, até t = 10)")
print(f"{'h':>7} {'erro máx':>10} {'ordem':>7}")
erros = []
for i, hh in enumerate(h_lista):
    t, v = resolver(1.0, 0.0, hh, 10.0)
    erros.append(max(abs(v - v_stokes(t, 1.0))))
    ordem = math.log(erros[i-1]/erros[i]) / math.log(h_lista[i-1]/hh) if i > 0 else float("nan")
    print(f"{hh:7.3f} {erros[i]:10.3e} {ordem:7.3f}")
plt.figure()
plt.loglog(h_lista, erros, "o-", label="RK4")
plt.loglog(h_lista, [erros[0]*(hh/h_lista[0])**4 for hh in h_lista], "k--", label="O(h⁴)")
plt.xlabel("h"); plt.ylabel("erro máximo"); plt.legend(); plt.grid()

# ---------------- TAREFAS 3 e 4: Re != 0 x Riccati ----------------
print("\nTAREFAS 3 e 4 - Re != 0 (St = 1)")
print(f"{'Re':>5} {'v* exata':>10} {'v(t_f) RK4':>11} {'RMSE':>10} {'redução v*':>11}")
t0, vs = resolver(1.0, 0.0, h, t_final)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(t0, vs, "k", label="Re → 0")
for Re in Re_lista:
    t, v = resolver(1.0, Re, h, t_final)
    print(f"{Re:5.2f} {v_terminal(Re):10.6f} {v[-1]:11.6f} {rmse(v, v_riccati(t, 1.0, Re)):10.2e}"
          f" {100*(1 - v_terminal(Re)):10.2f}%")
    ax1.plot(t, v, label=f"Re = {Re}")
    ax2.plot(t, vs - v, label=f"Re = {Re}")
ax1.set(xlim=(0, 10), xlabel="t*", ylabel="v*", title="Velocidade")
ax2.set(xlim=(0, 10), xlabel="t*", ylabel="v_Stokes - v", title="Desvio de Re → 0")
ax1.legend(); ax2.legend(); ax1.grid(); ax2.grid()
plt.show()
