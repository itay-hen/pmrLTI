"""Certified step response at one node of a stored graph: walk sum against adaptive local truncation.
Usage: rungraph.py WALKER graph.csr delta node degree out.json [tau ...]
Model: A = -(1+delta) D + W; unit step input and sensor at the same node; times 2k/h, k = 1..3, h = (1+delta)*degree."""
import json, subprocess, sys, re, os, tempfile
W, csr, delta, node, deg, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
taus = [float(x) for x in sys.argv[7:]]
h = (1 + delta) * deg; dt = 2.0 / h
def timed(cmd):
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True)
    rss = int(re.search(r"(\d+)\s+maximum resident set size", p.stderr).group(1)); wall = float(re.search(r"([\d.]+) real", p.stderr).group(1))
    return p.stdout, wall, rss
res = {"csr": os.path.basename(csr), "delta": delta, "node": node, "degree": deg, "dt": dt, "runs": []}
d = tempfile.mkdtemp()
def spec(tau, distR=3, Q=40):
    s = f"model csr file={csr}\ntimes dt={dt!r} T=3\nsensor 0 {node} 1.0 0.0\nsource 0 {node} 1.0 0.0\npattern step 0.0 0.0\nQ {Q}\ntau {tau!r}\nmode auto\ndist bfs {distR}\ntimelimit 120\n"
    p = os.path.join(d, "s.spec"); open(p, "w").write(s); return p
for tau in taus:
    o, wall, rss = timed([W, spec(tau)]); j = json.loads(o)
    y = j["outputs"][0]["re"]; cert = j["certificate"]["forced_per_unit_input"]
    r = {"tau": tau, "walk": {"y": y, "cert": cert, "rel_cert": cert / y[-1], "valid": j["certificate"]["valid"], "visited": j["stats"]["visited"], "max_depth": j["stats"]["max_depth"],
         "traversal_s": j["time"]["traversal_s"], "model_s": j["time"]["model_s"], "dist_s": j["time"]["dist_s"], "wall_s": wall, "rss": rss,
         "model_bytes": j["memory"]["model_storage_bytes"], "work_bytes": j["memory"]["path_stack_bytes"] + j["memory"]["dd_workspace_bytes"] + j["memory"]["output_bytes"]}}
    if j["certificate"]["valid"]:
        o, wall, rss = timed([W, "adaptive", spec(tau), repr(cert)]); a = json.loads(o)
        r["local"] = {"y": a["step"], "n": a["n"], "nnz": a["nnz"], "cert_f": a["cert_f"], "temporal": a["temporal_bound_step"], "build_s": a["build_s"], "solve_s": a["solve_s"], "matvecs": a["matvecs"],
                      "substeps": a["substeps"], "hit_maxn": a["hit_maxn"], "wall_s": wall, "rss": rss}
    res["runs"].append(r); json.dump(res, open(out, "w"), indent=1)
    w = r["walk"]; l = r.get("local")
    print(f"deg {deg} delta {delta} tau {tau:g}: walk y={w['y'][-1]:.8g} relcert={w['rel_cert']:.2e} visited={w['visited']:.3g} t={w['traversal_s']:.3g}s work={w['work_bytes']}B rss={w['rss']/2**20:.0f}MiB"
          + (f" | local y={l['y'][-1]:.8g} n={l['n']} t={l['build_s']+l['solve_s']:.3g}s (build {l['build_s']:.3g}, solve {l['solve_s']:.3g}) rss={l['rss']/2**20:.0f}MiB diff={abs(l['y'][-1]-w['y'][-1]):.2e}" if l else ""), flush=True)
