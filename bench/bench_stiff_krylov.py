"""Stiffness sweep of Sec. VI C with a Krylov integration on the adaptive local set (walker adaptive command with
KRYLOV_OUT; see bench_ensemble_krylov.py).  Usage: bench_stiff_krylov.py out.json   (walker binary: code/walker)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import scipy.linalg as sl
dt, T = 0.05, 100; L = 317; ctr = (L // 2) * L + L // 2; st = load_json("bench_stiff.json"); pats = [("kernel", []), ("step", [0.0])]; recs = []
for sC in [0.0, 1.0, 2.0, 3.0]:
    model = f"grid L={L} k0=1.0 ak=0.5 l0=8.0 al=0.5 C0=1.0 aC=0.5 sC={sC} seed=1"; S = [(0, ctr, 1.0)]
    eps = [r for r in st["records"] if r["sC"] == sC and r["method"] == "walker"][0]["cert_f"]
    w = walker(model, dt, T, S, S, pats, Q=600, tau=1e-10, dist="analytic")
    kf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kst.json"); os.environ["KRYLOV_OUT"] = kf; os.environ["KRYLOV_M"] = "200"
    a = run_adaptive(model, S, S, eps, dt, T, patterns=pats, dist="analytic"); k = json.load(open(kf)); H = k["H"]; M = len(H)
    Hm = np.zeros((M + 1, M)); 
    for j, col in enumerate(H): Hm[:len(col), j] = col
    yk = np.array(a["kernel"]); ys = np.array(a["step"]); best = None
    import time
    for m in list(range(5, M, 5)) + [M]:
        t0 = time.perf_counter(); Aug = np.zeros((m + 1, m + 1)); Aug[:m, :m] = Hm[:m, :m]; Aug[0, m] = 1.0; E = sl.expm(dt * Aug)
        x = np.zeros(m + 1); x[0] = 1; xs = np.zeros(m + 1); xs[m] = 1; cv = np.array(k["cv"][:m]); d = 0
        for i in range(1, T + 1):
            x = E @ x; xs = E @ xs; d = max(d, abs(k["beta0"] * cv @ x[:m] - yk[i]), abs(k["beta0"] * cv @ xs[:m] - ys[i]))
        te = time.perf_counter() - t0
        if d < max(1e-3 * eps, 1e-12): best = dict(m=m, arnoldi_s=k["tcum"][m - 1], small_expm_s=te, dev=d); break
    rec = dict(sC=sC, eps=eps, walk_s=w["time"]["traversal_s"], n=a["n"], build_s=a["build_s"], taylor_s=a["solve_s"], matvecs=a["matvecs"], normA=a["normA_inf"], krylov=best or dict(m=None, dev=d, M=M))
    print(rec, flush=True); recs.append(rec)
json.dump(recs, open(sys.argv[1], "w"), indent=1)
