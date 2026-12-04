"""High-dimensional sampling experiments. Usage: python3 bench/bench_highdim.py BINDIR  (binaries sampler, guided_barrier, guided_trial)"""
import json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code", "python"))
from highdim_exact import exact
BIN = sys.argv[1]; SEC = 6; SEEDS = [1, 2, 3, 4, 5]; OUT = os.path.join(HERE, "..", "data", "highdim.json")
def run(method, d, kap, k0, De, t, seed, sec=SEC, extra=()):
    if method in ("walk", "time"):
        return json.loads(subprocess.run([BIN + "/sampler", method] + [str(z) for z in (d, kap, k0, 0, De, t, sec, seed, *extra)], capture_output=True, text=True).stdout)
    s = subprocess.run([BIN + "/" + method] + [str(z) for z in (d, kap, k0, 0, De, t, sec, seed)], capture_output=True, text=True).stdout
    m = re.search(r"ln x = (\S+) \+- (\S+)", s); return {"mode": method, "lnx": float(m[1]), "err": float(m[2])}
METHODS = ["walk", "time", "guided_barrier", "guided_trial"]
res = json.load(open(OUT)) if os.path.exists(OUT) else {"seconds": SEC, "threads": 10, "stiff": [], "dim": [], "td": []}
def save(): json.dump(res, open(OUT, "w"), indent=1)
def case(d, kap, k0, De, t):
    x = exact(d, kap, k0, De, t, m=(48, 12, 4) if d >= 150 else (24, 6, 2) if De >= 10 else (34, 10, 4)); c = dict(d=d, kappa=kap, k0=k0, Delta=De, t=t, exact=x, runs={})
    for m in METHODS: c["runs"][m] = [run(m, d, kap, k0, De, t, s) for s in SEEDS]
    print(c["d"], De, x, {m: [round(r["lnx"] - x, 4) for r in v] for m, v in c["runs"].items()}, flush=True); return c
for De in (0, 3, 10, 30, 100, 300, 1000, 3000):
    if De not in [c["Delta"] for c in res["stiff"]]: res["stiff"].append(case(50, .5, 4, De, 1)); save()
for d in (5, 10, 20, 50, 100, 200):
    if d not in [c["d"] for c in res["dim"]]: res["dim"].append(case(d, .5, 4, 1000, 2)); save()
for name, extra in (("forced", (0, 1, 1, -.5)), ("A(t)", (1, .5, 0, 0)), ("forced A(t)", (1, .5, 1, -.5))):
    if name in [c["name"] for c in res["td"]]: continue
    kw = dict(a=extra[0], T0=extra[1], forced=bool(extra[2]), g=extra[3]); x = exact(50, .4, 4, 200, 1, **kw)
    r = [run("walk", 50, .4, 4, 200, 1, s, 20, extra) for s in SEEDS]; res["td"].append(dict(name=name, exact=x, runs=r, **kw)); print(name, x, [(q["lnx"], q["err"]) for q in r], flush=True); save()
