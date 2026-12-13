
import numpy as np
np.set_printoptions(linewidth=150)
import matplotlib.pyplot as plt

# ---------------- DADOS ----------------
T_baixo = 100.0
T_outras = 20.0
tol = 1e-6
max_iter = 100000
malhas = [5, 10, 20]       # nós internos em cada direção


# ---------------- MÉTODO ----------------
def gauss_seidel_placa(n, tol, max_iter):
    T = np.full((n + 2, n + 2), T_outras, dtype=float)   # dtype=float é ESSENCIAL
    T[1:n+1, 0] = T_baixo                                # borda de baixo (sem cantos)
    erros = []
    for it in range(max_iter):
        erro = 0.0
        for j in range(1, n + 1):
            for i in range(1, n + 1):
                antigo = T[i, j]
                T[i, j] = (T[i-1, j] + T[i+1, j] + T[i, j-1] + T[i, j+1]) / 4
                erro = max(erro, abs(T[i, j] - antigo))
        erros.append(erro)
        if erro < tol:
            break
    return T, erros


# ---------------- SOLUÇÃO ----------------
campos, historicos = {}, {}
print(f"{'n':>3} {'iterações':>10} {'T centro [°C]':>14} {'max|resíduo|':>13}")
for n in malhas:
    T, erros = gauss_seidel_placa(n, tol, max_iter)
    c = (n + 1) // 2
    r = 4*T[1:-1, 1:-1] - T[:-2, 1:-1] - T[2:, 1:-1] - T[1:-1, :-2] - T[1:-1, 2:]
    print(f"{n:3d} {len(erros):10d} {T[c, c]:14.6f} {abs(r).max():13.2e}")
    campos[n], historicos[n] = T, erros

print(f"\nNó (4,4) do enunciado, n = 5 -> T[3,3] = {campos[5][3, 3]:.6f} °C"
      "  (exato por simetria: (100+20+20+20)/4 = 40 °C)")
print("\nMatriz n = 5 (linha de cima = borda superior):")
print(np.round(campos[5].T[::-1], 4))

# ---------------- GRÁFICOS ----------------
fig, eixos = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, n in zip(eixos, malhas):
    im = ax.imshow(campos[n].T, origin="lower", extent=(0, 1, 0, 1), cmap="inferno",
                   vmin=T_outras, vmax=T_baixo)
    ax.set_title(f"n = {n} ({len(historicos[n])} it.)")
fig.colorbar(im, ax=eixos, label="T [°C]")

plt.figure()
for n in malhas:
    plt.semilogy(historicos[n], label=f"n = {n}")
plt.xlabel("varredura"); plt.ylabel("max |T_novo - T_antigo|"); plt.legend(); plt.grid()
plt.show()

# ---------------- QUESTÕES ----------------
# a) As bordas não são atualizadas porque são condições de contorno (temperaturas
#    impostas), não incógnitas. O laço só passa pelos nós internos.
# b) Jacobi usa só os valores da varredura anterior; Gauss-Seidel usa na hora cada
#    valor recém-calculado -> converge em ~metade das iterações e não precisa de cópia.
# c) Refinar a malha aumenta muito as iterações (n = 5 -> 56, 10 -> 178, 20 -> 598,
#    ~n^2): a informação da borda anda um nó por varredura. SOR (1 < lambda < 2) acelera.
