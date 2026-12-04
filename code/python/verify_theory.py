"""Checks of the off-diagonal series, the time-dependent formulas and the divided-difference
identities of the manuscript against independent references. Needs numpy, scipy."""
import itertools, math
import numpy as np
from scipy.linalg import expm, funm
from scipy.integrate import solve_ivp, quad

def dd(t, z):
    """Divided difference of exp(t z) on complex nodes, confluent allowed (Opitz)."""
    z = np.asarray(z, complex); n = len(z)
    return expm(t * (np.diag(z) + np.diag(np.ones(n - 1), -1)))[n - 1, 0]

def dd_f(f, z):
    z = np.asarray(z, complex)
    return sum(f(z[j]) / np.prod([z[j] - z[k] for k in range(len(z)) if k != j]) for j in range(len(z)))

ok = True
def check(name, err, tol):
    global ok; p = err <= tol; ok &= p
    print(f"{'PASS' if p else 'FAIL'}  {name:58s} {err:.1e} (tol {tol:.0e})")

rng = np.random.default_rng(3)
c = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)

# off-diagonal series: A = D0 + D1 P + D2 P^2, P cyclic shift on 3 states (P e_u = e_{u+1})
N = 3; perm = [lambda u: u, lambda u: (u + 1) % 3, lambda u: (u + 2) % 3]
D = [0.4 * c(N), 0.4 * c(N), 0.3 * c(N)]
A = np.zeros((N, N), complex)
for i in range(3):
    for u in range(N): A[perm[i](u), u] += D[i][perm[i](u)]
def series(weight, Qmax):
    out = np.zeros(N, complex)
    for q in range(Qmax + 1):
        for seq in itertools.product((1, 2), repeat=q):
            u = 0; w = 1; nodes = [D[0][0]]
            for i in seq: u = perm[i](u); w *= D[i][u]; nodes.append(D[0][u])
            out[u] += w * weight(nodes)
    return out
check("off-diagonal series, exp(tA) e_0", abs(series(lambda z: dd(1.0, z), 13) - expm(A)[:, 0]).max(), 1e-9)
def cosdd(z): return (dd(1j, z) + dd(-1j, z)) / 2
check("off-diagonal series, cos(A) e_0", abs(series(cosdd, 13) - (expm(1j*A) + expm(-1j*A))[:, 0] / 2).max(), 1e-9)

# constant A, exponential-sum forcing, explicit element formula
b = [(0, 0.7, -0.3 + 1.1j), (2, -0.4j, 0.5), (0, 0.2, D[0][0])]   # last one resonant
x0 = c(N); t = 0.9
def from_state(j, fac, Qmax=12):
    out = np.zeros(N, complex)
    for q in range(Qmax + 1):
        for seq in itertools.product((1, 2), repeat=q):
            u = j; w = 1; nodes = [D[0][j]]
            for i in seq: u = perm[i](u); w *= D[i][u]; nodes.append(D[0][u])
            out[u] += w * fac(nodes)
    return out
x = sum(x0[j] * from_state(j, lambda z: dd(t, z)) for j in range(N))
for j, amp, g in b: x = x + amp * from_state(j, lambda z: dd(t, z + [g]))
def rhs(s, y): 
    f = A @ y
    for j, amp, g in b: f[j] += amp * np.exp(g * s)
    return f
ref = solve_ivp(rhs, (0, t), x0, method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
check("constant A, forced, explicit element formula", abs(x - ref).max(), 1e-9)

# A(t) = A0 + sum_{i,k} exp(Lambda_ik t) D_ik P_i, state-dependent complex rates, P_0 included
E = c(N) * 0.5; K = 2
Dt = 0.28 * c(2, K, N); Lam = 0.6 * c(2, K, N)           # i = 0 (identity), 1 (shift)
def At(s):
    M = np.diag(E)
    for i in range(2):
        for k in range(K):
            for u in range(N): v = perm[i](u); M[v, u] += np.exp(Lam[i, k, v] * s) * Dt[i, k, v]
    return M
def td(j, fac, Qmax):
    out = np.zeros(N, complex); stack = [(j, 1.0, [], [j])]
    for q in range(Qmax + 1):
        new = []
        for u, w, lam, st in stack:
            L = [sum(lam[r:]) for r in range(q + 1)]
            out[u] += w * fac([E[st[r]] + L[r] for r in range(q + 1)], sum(lam))
            if q < Qmax:
                for i in range(2):
                    for k in range(K):
                        v = perm[i](u); new.append((v, w * Dt[i, k, v], lam + [Lam[i, k, v]], st + [v]))
        stack = new
    return out
def ode(f, a, t, y): return solve_ivp(f, (a, t), y, method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
t, s = 0.6, 0.25; Q = 8
phi0 = np.array([td(j, lambda y, L: dd(t, y), Q) for j in range(N)]).T
ref0 = np.array([ode(lambda a, y: At(a) @ y, 0, t, np.eye(N, dtype=complex)[j]) for j in range(N)]).T
check("A(t): Phi(t,0)", abs(phi0 - ref0).max(), 1e-5)
phis = np.array([td(j, lambda y, L: np.exp(s * L) * dd(t - s, y), Q) for j in range(N)]).T
refs = np.array([ode(lambda a, y: At(a) @ y, s, t, np.eye(N, dtype=complex)[j]) for j in range(N)]).T
check("A(t): Phi(t,s) with factor exp(s Lambda)", abs(phis - refs).max(), 1e-7)
wrong = np.array([td(j, lambda y, L: dd(t - s, y), Q) for j in range(N)]).T
print("      (without that factor the error is %.1e)" % abs(wrong - refs).max())
for Q_ in (4, 6, 8):
    e = abs(np.array([td(j, lambda y, L: dd(t, y), Q_) for j in range(N)]).T - ref0).max()
    print("      Phi(t,0) truncated at q = %d: error %.1e" % (Q_, e))
g = -0.2 + 0.9j
xf = td(1, lambda y, L: dd(t, y + [g + L]), Q)
def rf(a, y): f = At(a) @ y; f[1] += np.exp(g * a); return f
check("A(t): forcing node gamma + Lambda", abs(xf - ode(rf, 0, t, np.zeros(N, complex))).max(), 1e-5)

# identities
gam = c(4) * 0.6; tau = 1.1
def nested(q, up):
    if q == 0: return 1.0
    X, W = np.polynomial.legendre.leggauss(16)
    return sum(up/2*w * np.exp(gam[q-1]*up/2*(x+1)) * nested(q-1, up/2*(x+1)) for x, w in zip(X, W))
check("Identity 1 (q = 4)", abs(nested(4, tau) - dd(tau, [sum(gam[j:]) for j in range(4)] + [0])), 1e-12)
z = list(c(5)); a = 0.7 - 0.4j
check("Identity 2", abs(dd(tau, z) - np.exp(a*tau) * dd(tau, [y - a for y in z])), 1e-12)
def Q_(h): return quad(lambda u: h(u).real, 0, tau, epsabs=1e-14)[0] + 1j*quad(lambda u: h(u).imag, 0, tau, epsabs=1e-14)[0]
for m in range(4):
    v = sum((-1)**k * tau**(m-k)/math.factorial(m-k) * dd(tau, [0]*(k+1) + z) for k in range(m+1))
    check(f"integral of t^m/m! f_t, m = {m}", abs(Q_(lambda u: u**m/math.factorial(m)*dd(u, z)) - v), 1e-11)
check("integral of e^(bt) f_t", abs(Q_(lambda u: np.exp(a*u)*dd(u, z)) - np.exp(a*tau)*dd(tau, [-a]+z)), 1e-11)
print("ALL PASS" if ok else "FAILURES"); raise SystemExit(not ok)
