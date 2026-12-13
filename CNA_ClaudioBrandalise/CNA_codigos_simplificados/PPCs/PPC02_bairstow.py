
import cmath
import math
import numpy as np

tol = 1e-10
max_iter = 200


# ---------------- POLINÔMIOS ----------------
def horner(a, x):
    y = 0
    for c in reversed(a):
        y = y*x + c
    return y


def mult(p, q):
    r = [0.0]*(len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        for j, qj in enumerate(q):
            r[i + j] += pi*qj
    return r


def soma(p, q):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]


def de_raizes(raizes):
    """Coeficientes de (x - r1)(x - r2)...(x - rn)."""
    a = [1.0]
    for r in raizes:
        a = mult(a, [-r, 1.0])
    return [complex(c).real for c in a]


def det_polinomial(M):
    """det de uma matriz cujos elementos são polinômios (Laplace pela 1a linha)."""
    n = len(M)
    if n == 1:
        return M[0][0]
    d = [0.0]
    for j in range(n):
        menor = [[M[i][c] for c in range(n) if c != j] for i in range(1, n)]
        termo = mult(M[0][j], det_polinomial(menor))
        d = soma(d, termo if j % 2 == 0 else [-t for t in termo])
    return d


# ---------------- BAIRSTOW ----------------
def raizes_quadratica(r, s):
    """Raízes de x^2 - r x - s = 0."""
    D = cmath.sqrt(r*r + 4*s)
    z = [(r + D)/2, (r - D)/2]
    return [w.real if abs(w.imag) < 1e-12 else w for w in z]


def bairstow(a, r, s, tol=tol, max_iter=max_iter, mostrar=True):
    a = [float(c) for c in a]
    raizes, its = [], []
    while len(a) - 1 >= 3:
        n = len(a) - 1
        for it in range(1, max_iter + 1):
            b = [0.0]*(n + 1)                # divisão por x^2 - r x - s
            c = [0.0]*(n + 1)                # 2a divisão (derivadas)
            b[n] = a[n]
            b[n-1] = a[n-1] + r*b[n]
            for i in range(n - 2, -1, -1):
                b[i] = a[i] + r*b[i+1] + s*b[i+2]
            c[n] = b[n]
            c[n-1] = b[n-1] + r*c[n]
            for i in range(n - 2, 0, -1):
                c[i] = b[i] + r*c[i+1] + s*c[i+2]
            # c2 dr + c3 ds = -b1 ;  c1 dr + c2 ds = -b0   (Cramer)
            det = c[2]*c[2] - c[3]*c[1]
            dr = (-b[1]*c[2] + c[3]*b[0]) / det
            ds = (-b[0]*c[2] + c[1]*b[1]) / det
            r, s = r + dr, s + ds
            if not (math.isfinite(r) and math.isfinite(s)):
                raise ArithmeticError("Bairstow divergiu")
            if max(abs(dr), abs(ds)) < tol:
                break
        par = raizes_quadratica(r, s)
        raizes += par
        its.append(it)
        if mostrar:
            print(f"  fator {len(its)}: {it:3d} it.  r = {r:.10f}  s = {s:.10f}  ->  {par[0]:.8g}, {par[1]:.8g}")
        b = [0.0]*(n + 1)                    # deflação: fica o quociente
        b[n] = a[n]
        b[n-1] = a[n-1] + r*b[n]
        for i in range(n - 2, -1, -1):
            b[i] = a[i] + r*b[i+1] + s*b[i+2]
        a = b[2:]
    if len(a) == 3:
        raizes += raizes_quadratica(-a[1]/a[2], -a[0]/a[2])
    elif len(a) == 2:
        raizes.append(-a[0]/a[1])
    return raizes, its


def erro_max(achadas, referencia):
    return max(min(abs(complex(r) - complex(e)) for e in achadas) for r in referencia)


# ---------------- TAREFA 2: validação ----------------
print("TAREFA 2 - Validação (7a ordem)")
raizes_ref = [-3, -1, 2, 4, 5, 1+2j, 1-2j]
a7 = de_raizes(raizes_ref)
print("coef [a0..a7] =", [round(c, 6) for c in a7])
achadas, _ = bairstow(a7, -1.0, -1.0)
print(f"maior erro = {erro_max(achadas, raizes_ref):.2e}")

# ---------------- TAREFA 3: chutes ----------------
print("\nTAREFA 3 - Influência de (r0, s0)")
for r0, s0 in [(-1, -1), (0.5, 0.5), (2, -3), (-3, 3), (1, 1), (0, 0), (3, -3), (-2.5, -2.5)]:
    try:
        achadas, its = bairstow(a7, r0, s0, mostrar=False)
        print(f"  ({r0:5}, {s0:5}): 1o fator em {its[0]:3d} it., total {sum(its):3d} it., "
              f"erro {erro_max(achadas, raizes_ref):.1e}")
    except (ArithmeticError, ZeroDivisionError) as e:
        print(f"  ({r0:5}, {s0:5}): falhou ({e})")

# ---------------- TAREFA 4: sistema da APC 2 ----------------
m = [2.0, 1.5, 1.0]          # massas [kg]
k = [800.0, 600.0, 400.0]    # rigidezes [N/m]
c = [4.0, 3.0, 2.0]          # amortecimentos [N s/m]


def cadeia(v):
    """Matriz tridiagonal de parede-elem1-m1-elem2-m2-elem3-m3 (extremo livre)."""
    n = len(v)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = v[i] + (v[i+1] if i + 1 < n else 0)
        if i + 1 < n:
            A[i, i+1] = A[i+1, i] = -v[i+1]
    return A


M, K, C = np.diag(m), cadeia(k), cadeia(c)
n = len(m)
# cada elemento de (lambda^2 M + lambda C + K) é o polinômio [K_ij, C_ij, M_ij]
P = det_polinomial([[[K[i, j], C[i, j], M[i, j]] for j in range(n)] for i in range(n)])
print("\nTAREFA 4 - Polinômio característico (ordem crescente):")
print("  ", [round(float(x), 6) for x in P])
print("   APC 2 à mão: [192000000, 2880000, 2374400, 23624, 5359, 26.5, 3]")
lambdas, _ = bairstow(P, -1.0, -1.0)

# ---------------- TAREFA 5: interpretação ----------------
# frequências sem amortecimento: det(K - w^2 M) = 0 (polinômio em w^2)
P0 = det_polinomial([[[K[i, j], -M[i, j]] for j in range(n)] for i in range(n)])
w2, _ = bairstow(P0, -1.0, -1.0, mostrar=False)
w0 = sorted(math.sqrt(complex(x).real) for x in w2)
pares = sorted([complex(z) for z in lambdas if complex(z).imag > 0], key=lambda z: z.imag)
print("\nTAREFA 5 - lambda = sigma +- i wd")
print(f"{'modo':>4} {'sigma':>10} {'wd [rad/s]':>11} {'fd [Hz]':>8} {'wn':>9} {'zeta [%]':>9}"
      f" {'tau [s]':>8} {'w sem amort.':>12}")
for i, (lam, w) in enumerate(zip(pares, w0), 1):
    wn = abs(lam)
    print(f"{i:4d} {lam.real:10.5f} {lam.imag:11.5f} {lam.imag/(2*math.pi):8.4f} {wn:9.5f} "
          f"{-100*lam.real/wn:9.4f} {-1/lam.real:8.3f} {w:12.5f}")
print("Todas as partes reais < 0 -> ESTÁVEL?", all(complex(z).real < 0 for z in lambdas))
print(f"Vieta: soma das raízes = {sum(complex(z) for z in lambdas).real:.8f}  "
      f"-a5/a6 = {-P[5]/P[6]:.8f}")
