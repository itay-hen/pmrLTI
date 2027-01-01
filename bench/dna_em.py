"""Monte Carlo EM for (t, kappa, lambda) of the CpG model from one pair of sequences.
Usage: dna_em.py BIN/seqwalk file L walk|time seconds iterations"""
import subprocess, json, sys
BIN = sys.argv.pop(1)
f, L, mode, sec, iters = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
t, kappa, lam = 0.02, 2.0, 5.0
for it in range(iters):
    d = json.loads(subprocess.run([BIN, f, str(L), repr(t), repr(kappa), repr(lam), sec, str(100 + it), mode], capture_output=True, text=True).stdout)
    c = d["chains"]; m = lambda k: sum(x[k] for x in c) / len(c)
    pTA = d["pi"][3] + d["pi"][0]
    ntv, nts, ncp, Etv, Ets, Ecp = m("ntv"), m("nts"), m("ncp"), m("Etv"), m("Ets"), m("Ecp")
    a = ntv / Etv; k2 = nts / (Ets - pTA * Ecp) / a; l2 = ncp / (pTA * Ecp) / (a * k2)
    print(f"it {it}: t={t:.6f} kappa={kappa:.4f} lam={lam:.4f} | q={m('q'):.2f} ntv={ntv:.2f} nts={nts:.2f} ncp={ncp:.2f} acc={m('acc'):.3f} moves={sum(x['moves'] for x in c):.3g} -> t={a*t:.6f} kappa={k2:.4f} lam={l2:.4f}", flush=True)
    t, kappa, lam = a * t, k2, l2
