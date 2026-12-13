
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ---------------- DADOS ----------------
r_min, r_max, s_min, s_max = -3.0, 3.0, -3.0, 3.0
N = 500             # resolução da grade (N x N)
tol = 1e-8
max_iter = 100

# polinômio de validação: raízes -3, -1, 2, 4, 5, 1+2j, 1-2j
a_validacao = [-600.0, 10.0, 367.0, -219.0, 50.0, 16.0, -9.0, 1.0]
# polinômio da APC 2 com lambda = 20 mu (raízes ficam O(1)) e dividido por a6
P = [192000000.0, 2880000.0, 2374400.0, 23624.0, 5359.0, 26.5, 3.0]
a_apc2 = [P[i]*20.0**i for i in range(7)]
a_apc2 = [x/a_apc2[-1] for x in a_apc2]


# ---------------- MÉTODO (vetorizado) ----------------
def mapa_bairstow(a, R, S):
    n = len(a) - 1
    r, s = R.copy(), S.copy()
    iters = np.full(r.shape, -1)
    ativo = np.ones(r.shape, bool)
    with np.errstate(all="ignore"):
        for k in range(1, max_iter + 1):
            b = [0*r]*(n + 1); c = [0*r]*(n + 1)
            b[n] = a[n] + 0*r
            b[n-1] = a[n-1] + r*b[n]
            for i in range(n - 2, -1, -1):
                b[i] = a[i] + r*b[i+1] + s*b[i+2]
            c[n] = b[n]
            c[n-1] = b[n-1] + r*c[n]
            for i in range(n - 2, 0, -1):
                c[i] = b[i] + r*c[i+1] + s*c[i+2]
            det = c[2]*c[2] - c[3]*c[1]
            dr = (-b[1]*c[2] + c[3]*b[0]) / det
            ds = (-b[0]*c[2] + c[1]*b[1]) / det
            r = np.where(ativo, r + dr, r)
            s = np.where(ativo, s + ds, s)
            passo = np.maximum(abs(dr), abs(ds))
            conv = ativo & (passo < tol)
            iters[conv] = k
            div = ativo & ~(np.isfinite(r) & np.isfinite(s) & np.isfinite(passo)
                            & (abs(r) < 1e6) & (abs(s) < 1e6))
            ativo &= ~(conv | div)
            if not ativo.any():
                break
    return iters, r, s


def fractal(a, titulo):
    R, S = np.meshgrid(np.linspace(r_min, r_max, N), np.linspace(s_min, s_max, N))
    iters, r, s = mapa_bairstow(a, R, S)
    ok = iters > 0
    # bacia = qual fator (r, s) final; fatores iguais têm (r, s) iguais
    chave = np.round(r, 5) + 1j*np.round(s, 5)
    fatores, bacia = np.unique(chave[ok], return_inverse=True)
    mapa_bacia = np.full(R.shape, np.nan)
    mapa_bacia[ok] = bacia

    print(f"{titulo}: convergiu em {100*ok.mean():.1f} % dos chutes; "
          f"mediana = {np.median(iters[ok]):.0f} it.; máx = {iters[ok].max()} it.")
    for i, f in enumerate(fatores):
        rr, ss = f.real, f.imag
        x1, x2 = (rr + np.sqrt(complex(rr*rr + 4*ss)))/2, (rr - np.sqrt(complex(rr*rr + 4*ss)))/2
        print(f"   bacia {i}: x^2 - ({rr:.4g}) x - ({ss:.4g}) -> raízes {x1:.3g}, {x2:.3g}"
              f"   ({100*np.mean(mapa_bacia == i):.1f} % da janela)")

    ext = (r_min, r_max, s_min, s_max)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    cm = plt.get_cmap("viridis").copy(); cm.set_bad("black")
    im = ax1.imshow(np.ma.masked_where(~ok, iters), origin="lower", extent=ext, cmap=cm,
                    aspect="auto", norm=LogNorm(1, max_iter))
    fig.colorbar(im, ax=ax1, label="iterações")
    ax1.set(xlabel="r0", ylabel="s0", title=f"{titulo}\niterações (preto = divergiu)")
    cm2 = plt.get_cmap("tab20").copy(); cm2.set_bad("black")
    im = ax2.imshow(np.ma.masked_invalid(mapa_bacia), origin="lower", extent=ext, cmap=cm2,
                    aspect="auto")
    fig.colorbar(im, ax=ax2, label="bacia (índice impresso no console)")
    ax2.set(xlabel="r0", ylabel="s0", title="bacias de atração")


fractal(a_validacao, "Polinômio de validação (7a ordem)")
fractal(a_apc2, "Polinômio da APC 2 (λ = 20 μ)")
plt.show()
