"""Checks of the local-truncation bounds (undirected balls, arbitrary sets, iterated certificate)
against dense exponentials on random and directed systems. Needs numpy, scipy."""
import numpy as np
from scipy.linalg import expm
rng = np.random.default_rng(11); bad = 0; n = 0; worst = 0.0
def dist(adj, src):
    d = np.full(len(adj), 10**6); d[src] = 0; f = [src]
    while f:
        g = []
        for u in f:
            for v in np.flatnonzero(adj[u]):
                if d[v] > d[u] + 1: d[v] = d[u] + 1; g.append(v)
        f = g
    return d
for trial in range(150):
    N = 14; mu = rng.uniform(.2, .9); R = np.zeros((N, N), complex)
    for i in range(N): R[i, (i - 1) % N] = rng.normal() + 1j * rng.normal()   # directed cycle
    for _ in range(rng.integers(0, 8)):
        i, j = rng.choice(N, 2, replace=False); R[i, j] = rng.normal() + 1j * rng.normal()
    h = abs(R).sum(1) / mu * rng.uniform(1, 2, N); A = R + np.diag(-h + 1j * rng.normal(size=N))
    M = abs(R) / h[:, None]; mu = M.sum(1).max()
    src = 0; sen = int(rng.integers(0, 3)); c = np.eye(N)[sen]; b = np.eye(N)[src].astype(complex)
    back = dist(abs(R.T) > 0, src)                 # hops along edges source -> l  (edge j->i has R_ij)
    und = dist((abs(R) + abs(R.T)) > 0, src)
    for kind in ("ball", "random"):
        if kind == "ball": r = int(rng.integers(und[sen], und[sen] + 3)); S = und <= r
        else: S = rng.random(N) < .5; S[[src, sen]] = True
        ek = es = 0.0; I = np.flatnonzero(S); AS = A[np.ix_(I, I)]
        for t in np.linspace(.05, 8, 30) / np.median(h):
            E = expm(t * A); ES = expm(t * AS)
            ek = max(ek, abs(c @ E @ b - c[I] @ ES @ b[I]))
            y = c @ np.linalg.solve(A, (E - np.eye(N)) @ b); yS = c[I] @ np.linalg.solve(AS, (ES - np.eye(len(I))) @ b[I])
            es = max(es, abs(y - yS))
        for e, nu in ((ek, 1.0), (es, 1 / h[src])):
            bounds = []
            if kind == "ball": bounds.append(mu ** (2 * r + 2 - und[sen]) / (1 - mu) * nu)
            MS = M[np.ix_(I, I)]; O = np.flatnonzero(~S)
            a = nu / (1 - mu) * (M[np.ix_(I, O)] * mu ** np.minimum(back[O], 10**3)).sum(1) if len(O) else np.zeros(len(I))
            z = np.linalg.solve(np.eye(len(I)) - MS.T, c[I]); bounds.append(a @ z)
            zo = np.zeros(len(I))
            for _ in range(4): zn = c[I] + MS.T @ zo; dz = abs(zn - zo).sum(); zo = zn
            it = a @ zo + a.max(initial=0) * mu / (1 - mu) * dz
            bad += it < a @ z * (1 - 1e-12); n += 1
            for B in bounds: bad += e > B + 1e-13; n += 1; worst = max(worst, (e - 1e-13) / B if B > 1e-12 else 0)
# a ball of directed reachability fails on the three-cycle
P = np.roll(np.eye(3), 1, 0); Ac = -np.eye(3) + .5 * P; G = -np.linalg.inv(Ac)[0, 0] - 1
print("three-cycle: stationary error %.6f, directed-ball formula %.6f" % (G, .5**4 / .5))
print("%d checks, %d violations, largest error/bound %.3f" % (n, bad, worst)); raise SystemExit(bool(bad))
