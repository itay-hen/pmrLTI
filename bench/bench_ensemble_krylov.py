"""Sec. VI D ensemble (mu = 0.57, target 1e-4, degrees 16 and 32) with a Krylov time integration on the adaptive
local set.  The walker's adaptive command, run with KRYLOV_OUT set, also performs an Arnoldi iteration from the
source on the retained set; here the kernel and step response are evaluated from the Hessenberg matrix and the
smallest Krylov dimension that agrees with the certified Taylor outputs to 1e-8 on the whole time grid is recorded
with its time.  Usage: bench_ensemble_krylov.py out.json   (walker binary: code/walker)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from common import *
import scipy.linalg as sl
dt, T = 0.05, 100; eps = 1e-4; pats = [("kernel", []), ("step", [0.0])]; dist = dict(dist="bfs", distR=3)
out = sys.argv[1]; recs = json.load(open(out)) if os.path.exists(out) else []
done = {(r["deg"], r["seed"], r["actuator"]) for r in recs}
def krylov(kf, a):
    k = json.load(open(kf)); H = k["H"]; M = len(H); Hm = np.zeros((M + 1, M)); 
    for j, col in enumerate(H): Hm[:len(col), j] = col
    yk = np.array(a["kernel"]); ys = np.array(a["step"]); res = None
    for m in list(range(5, M + 1, 5)):
        Aug = np.zeros((m + 1, m + 1)); Aug[:m, :m] = Hm[:m, :m]; Aug[0, m] = 1.0
        E = sl.expm(dt * Aug); x = np.zeros(m + 1); x[0] = 1; xs = np.zeros(m + 1); xs[m] = 1; cv = np.array(k["cv"][:m]); dk = ds = 0
        for i in range(1, T + 1):
            x = E @ x; xs = E @ xs
            dk = max(dk, abs(k["beta0"] * cv @ x[:m] - yk[i])); ds = max(ds, abs(k["beta0"] * cv @ xs[:m] - ys[i]))
        if max(dk, ds) < 1e-8: res = dict(m=m, arnoldi_s=k["tcum"][m - 1], dev_kernel=dk, dev_step=ds, peak_rss_kb=k["peak_rss_kb"]); break
    return res or dict(m=None, last_dev=max(dk, ds), M=M)
for K, l0 in [(8, 20.0), (16, 40.0)]:
    for seed in [7, 11, 23]:
        model = f"permnet nbits=64 K={K} g0=1.0 ag=0.5 l0={l0} al=0.5 C0=1.0 aC=0.5 seed={seed}"
        for act in [1234567, 987654321, 2 ** 40 + 12345]:
            if (2 * K, seed, act) in done: continue
            Sx = [(0, act, 1.0)]; B = [(0, act, 1.0)]
            w, att = tau_search(model, dt, T, Sx, B, pats, eps, "forced_per_unit_input", Q=600, budget_s=1800, **dist)
            kf = os.path.join(os.path.dirname(out), f"kry_{2*K}_{seed}_{act}.json"); os.environ["KRYLOV_OUT"] = kf
            a = run_adaptive(model, Sx, B, eps, dt, T, patterns=pats, which="f", sfrac=0.9, maxnodes=2e7, **dist)
            kr = krylov(kf, a); os.remove(kf)
            rec = dict(deg=2 * K, seed=seed, actuator=act, walk_final_s=w["time"]["traversal_s"], walk_search_s=sum(x["traversal_s"] + x["setup_s"] for x in att),
                       walk_reached=w["target_reached"], walk_rss_kb=w["memory"]["peak_rss_kb"], n=a["n"], build_s=a["build_s"], taylor_s=a["solve_s"], matvecs=a["matvecs"],
                       local_rss_kb=a["peak_rss_kb"], krylov=kr)
            recs.append(rec); json.dump(recs, open(out, "w"), indent=1)
            print(rec, flush=True)
