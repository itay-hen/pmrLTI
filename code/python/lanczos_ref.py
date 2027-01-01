"""Full-state reference for the step response at one node of a stored symmetric graph model:
y(t) = e_m^T A^{-1} (e^{tA} - I) e_m by the Lanczos method (three vectors of length N).
Usage: lanczos_ref.py graph.csr node degree delta [tol]"""
import sys, time, resource, numpy as np, scipy.sparse as sp
csr, node, deg, delta = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); tol = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-10
t0 = time.perf_counter()
with open(csr, "rb") as f:
    assert f.read(8) == b"PMRCSR1\x00"; n, nnz, isc = np.fromfile(f, dtype=np.int64, count=3)
    d = np.fromfile(f, dtype=np.float64, count=n); rp = np.fromfile(f, dtype=np.uint64, count=n + 1).astype(np.int64); ci = np.fromfile(f, dtype=np.uint32, count=nnz).astype(np.int32)
W = sp.csr_matrix((np.ones(nnz, dtype=np.float32), ci, rp), shape=(n, n))
t_load = time.perf_counter() - t0
h = (1 + delta) * deg; ts = np.array([2.0, 4.0, 6.0]) / h
def f_of(T):
    w, V = np.linalg.eigh(T); c = V[0] ** 2
    return np.array([np.sum(c * np.where(np.abs(w * t) > 1e-12, np.expm1(w * t) / w, t)) for t in ts])
t1 = time.perf_counter()
v = np.zeros(n); v[node] = 1.0; vp = np.zeros(n); beta = 0.0; al = []; be = []; prev = None; m = 0
while True:
    w = W @ v; w += d * v; w -= beta * vp; a = float(v @ w); w -= a * v; al.append(a); beta = float(np.linalg.norm(w)); m += 1
    if m % 10 == 0 or beta == 0:
        T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1); y = f_of(T)
        if prev is not None and np.max(np.abs(y - prev)) <= tol * abs(y[-1]): break
        prev = y
        if beta == 0 or m >= 2000: break
    be.append(beta); vp = v; v = w / beta
t_solve = time.perf_counter() - t1
print(f'{{"n": {n}, "iterations": {m}, "load_s": {t_load:.3f}, "solve_s": {t_solve:.3f}, "y": {y.tolist()}, "rss_mib": {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f}}}')
