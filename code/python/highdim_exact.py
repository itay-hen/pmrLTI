"""Exact ln x_0(t) for the high-dimensional test problem with cp=0, by lumping over coordinate permutations and signs.
State: numbers of coordinates with |x_i| = 1,2,3,.. .  Truncation is checked by enlarging it."""
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import solve_ivp

def lumped(d, kap, k0, De, m):
    S = [s for s in itertools.product(*(range(k + 1) for k in m)) if sum(s) <= d]; ix = {s: i for i, s in enumerate(S)}
    R, C, Vv, diag = [], [], [], np.zeros(len(S))
    for s in S:
        i = ix[s]; n = (d - sum(s),) + s
        diag[i] = -k0 * sum(n[k] * k * k for k in range(len(n))) - (De if sum(n[k] * (k % 2) for k in range(len(n))) % 2 else 0)
        for k in range(len(n)):
            for l, mult in ((k + 1, 2 if k == 0 else 1), (k - 1, 1)):
                if 0 <= l < len(n) and n[k]:
                    q = list(n); q[k] -= 1; q[l] += 1; q = tuple(q[1:])
                    if q in ix: R.append(i); C.append(ix[q]); Vv.append(kap * mult * n[k])
    return sp.csr_matrix((Vv, (R, C)), shape=(len(S),) * 2), diag, ix[(0,) * len(m)]

def exact(d, kap, k0, De, t, m=(24, 6, 2), a=0.0, T0=1.0, forced=False, g=0.0):
    H, dg, i0 = lumped(d, kap, k0, De, m); n = len(dg); D = sp.diags(dg)
    if a == 0 and not forced:
        return float(np.log(expm_multiply(sp.csr_matrix(H + D) * t, np.ones(n))[i0]))
    f = lambda s, y: (1 + a * np.exp(-s / T0)) * (H @ y) + dg * y + (np.exp(g * s) if forced else 0)
    J = lambda s, y: sp.csc_matrix((1 + a * np.exp(-s / T0)) * H + D)
    y = solve_ivp(f, (0, t), np.zeros(n) if forced else np.ones(n), method="Radau", jac=J, rtol=1e-9, atol=1e-12).y[i0, -1]
    return float(np.log(y))

def gauss_error(d, kap, k0, De, t, m=(24, 6, 2), **kw):
    """error of the 10-point Gauss rule for int <q>/k dk, with <q>/k = d ln x/dk by central differences"""
    X, W = np.polynomial.legendre.leggauss(10); s = 0
    for x, w in zip(X, W):
        k = kap * (1 + x) / 2; h = 1e-3 * k
        s += w * kap / 2 * (exact(d, k + h, k0, De, t, m, **kw) - exact(d, k - h, k0, De, t, m, **kw)) / (2 * h)
    return s - (exact(d, kap, k0, De, t, m, **kw) - exact(d, 1e-9, k0, De, t, (1, 0), **kw))
