"""Rival for the real-network runs: the smallest ball around the node whose certified spatial bound (ball bound,
mu^(2r+2)/(1-mu)/h) is below the walk sum's certificate, then a Lanczos solve on the ball (converged to 1e-10,
not certified in time).  Usage: ball_lanczos.py realgraph.json graph_name delta graph.csr out.json"""
import sys, json, time, numpy as np, scipy.sparse as sp
data, gname, delta, csr, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
with open(csr, "rb") as f:
    f.read(8); n, nnz, isc = np.fromfile(f, dtype=np.int64, count=3)
    d = np.fromfile(f, dtype=np.float64, count=n); rp = np.fromfile(f, dtype=np.uint64, count=n + 1).astype(np.int64); ci = np.fromfile(f, dtype=np.uint32, count=nnz).astype(np.int32)
W = sp.csr_matrix((np.ones(nnz, dtype=np.float64), ci, rp), shape=(n, n)); mu = 1 / (1 + delta); res = []
def solve(S, node, ts):
    A = W[S][:, S].tocsr(); dS = d[S]; i0 = int(np.searchsorted(S, node))
    def f_of(T):
        w, V = np.linalg.eigh(T); c = V[0] ** 2
        return np.array([np.sum(c * np.expm1(w * t) / w) for t in ts])
    t1 = time.perf_counter(); v = np.zeros(len(S)); v[i0] = 1; vp = np.zeros(len(S)); beta = 0.0; al = []; be = []; prev = None; m = 0
    while True:
        w = A @ v + dS * v - beta * vp; a = float(v @ w); w -= a * v; al.append(a); beta = float(np.linalg.norm(w)); m += 1
        if m % 5 == 0 or beta < 1e-300:
            y = f_of(np.diag(al) + np.diag(be, 1) + np.diag(be, -1))
            if beta < 1e-300 or (prev is not None and np.max(np.abs(y - prev)) <= 1e-10 * abs(y[-1])): break
            prev = y
        be.append(beta); vp = v; v = w / beta
    return y, m, time.perf_counter() - t1, A.nnz
for f in json.load(open(data))["runs"]:
    if f["graph"] != gname or f["delta"] != delta: continue
    node, deg = f["node"], f["degree"]; h = (1 + delta) * deg; ts = np.array([2.0, 4.0, 6.0]) / h; cache = {}
    for r in f["runs"]:
        w = r["walk"]
        if not w["valid"]: continue
        rad = 1
        while mu ** (2 * rad + 2) / (1 - mu) / h > w["cert"]: rad += 1
        if rad not in cache:
            t0 = time.perf_counter(); mask = np.zeros(n, dtype=bool); mask[node] = True; front = np.array([node])
            for _ in range(rad):
                nb = np.unique(W[front].indices); front = nb[~mask[nb]]; mask[front] = True
            S = np.flatnonzero(mask); tb = time.perf_counter() - t0
            if len(S) > 2_000_000: cache[rad] = dict(radius=rad, n=int(len(S)), too_large=True)
            else:
                t0 = time.perf_counter(); y, m, tsol, nz = solve(S, node, ts); tb += time.perf_counter() - t0 - tsol
                cache[rad] = dict(radius=rad, n=int(len(S)), nnz=int(nz), y=y.tolist(), iterations=m, solve_s=tsol, build_s=tb, bound=mu ** (2 * rad + 2) / (1 - mu) / h)
        e = dict(delta=delta, node=node, degree=deg, tau=r["tau"], walk_cert=w["cert"], walk_s=w["traversal_s"], local_s=r["local"]["solve_s"], **cache[rad]); res.append(e)
        json.dump(res, open(out, "w"), indent=1)
        print(f"{gname} mu={mu:.2f} deg={deg} cert={w['rel_cert']:.1e}: walk {w['traversal_s']:.3g}s local {r['local']['solve_s']:.3g}s | ball r={rad} n={e['n']} " + ("too large" if e.get("too_large") else f"lanczos {e['solve_s']:.3g}s ({e['iterations']} its) build {e['build_s']:.2f}s relbound {e['bound']/e['y'][-1]:.1e} |y-walk|/cert {abs(e['y'][-1]-w['y'][-1])/w['cert']:.3f}"), flush=True)
