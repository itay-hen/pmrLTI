"""Log-likelihood of the CpG model by thermodynamic integration from the independent-site model,
five runs per sampler.  Usage: dna_lr.py BIN/seqwalk data/dna_human_chimp.txt OUT.json"""
import subprocess, json, sys, math, numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
BIN, f, OUT = sys.argv[1:4]; L = 19841
x, y = open(f).read().split()[:2]; code = {'A':0,'C':1,'G':2,'T':3}
X = np.array([code[c] for c in x[:L]]); Y = np.array([code[c] for c in y[:L]])
pi = (np.bincount(X, minlength=4) + np.bincount(Y, minlength=4)) / (2 * L)
cnt = np.zeros((4, 4)); np.add.at(cnt, (X, Y), 1)
def lnP0(t, kappa):
    Q = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            if a != b: Q[a, b] = pi[b] * (kappa if (a ^ b) == 2 else 1)
        Q[a, a] = -Q[a].sum()
    return float((cnt * np.log(expm(t * Q))).sum())
t, kappa, lam = 0.007060, 4.074, 6.57
r = minimize(lambda p: -lnP0(math.exp(p[0]), math.exp(p[1])), [math.log(t), math.log(kappa)], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-9))
t0, k0 = math.exp(r.x[0]), math.exp(r.x[1])
print(f"independent-site model: max lnP = {-r.fun:.4f} at t={t0:.6f} kappa={k0:.4f};  lnP0 at CpG-model (t,kappa) = {lnP0(t, kappa):.4f}", flush=True)
out = {"t": t, "kappa": kappa, "lam": lam, "lnP0_max": -r.fun, "t0": t0, "kappa0": k0, "lnP0_at_fit": lnP0(t, kappa), "runs": {}}
for mode in ("walk", "time"):
    ds = []
    for sd in range(1, 6):
        d = json.loads(subprocess.run([BIN, f, str(L), repr(t), repr(kappa), repr(lam), "30", str(sd), mode, "12", "1"], capture_output=True, text=True).stdout)
        ds.append(d["dlnP"]); out["runs"].setdefault(mode, []).append({"dlnP": d["dlnP"], "moves": sum(c["moves"] for c in d["chains"]), "scores": [(c["lam"], c["score_lnlam"]) for c in d["chains"]]})
    m = np.mean(ds); print(mode, "dlnP runs", [round(v, 4) for v in ds], f"mean {m:.4f} sd {np.std(ds, ddof=1):.4f}", "moves %.3g" % np.mean([r_["moves"] for r_ in out["runs"][mode]]), flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
