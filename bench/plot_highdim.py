"""Figure: rms error of ln x_0(t) over 5 seeds against exact values, for the four samplers (data/highdim.json)."""
import json, math, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); r = json.load(open(os.path.join(H, "..", "data", "highdim.json")))
M = [("walk", "walks, $f_t$ (this work)", "#0072B2", "o", "-"), ("time", "walks, sampled hop times", "#D55E00", "s", "--"),
     ("guided_barrier", "guided simulation (barrier)", "#009E73", "^", ":"), ("guided_trial", "guided simulation (trial fn.)", "#CC79A7", "v", "-.")]
TOP = 3.0
def rms(c, m): return math.sqrt(sum((q["lnx"] - c["exact"]) ** 2 for q in c["runs"][m]) / len(c["runs"][m]))
plt.rcParams.update({"font.size": 8, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6})
fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.0), sharey=True)
for a, key, xk, lab in ((ax[0], "stiff", "Delta", r"barrier $\Delta$ ($d=50$)"), (ax[1], "dim", "d", r"dimension $d$ ($\Delta=1000$)")):
    cs = r[key]
    for m, name, col, mk, ls in M:
        xs = [max(c[xk], 1) if key == "stiff" else c[xk] for c in cs]; ys = [rms(c, m) for c in cs]
        a.plot(xs, [min(y, TOP) for y in ys], ls, color=col, lw=1.2, marker=mk, ms=3.5, mec="white", mew=.5, label=name, zorder=3 if m == "walk" else 2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(3e-5, TOP * 1.4); a.set_xlabel(lab); a.grid(alpha=.25, lw=.4)
    for s in ("top", "right"): a.spines[s].set_visible(False)
ax[0].set_xticks([1, 10, 100, 1000]); ax[0].set_xticklabels(["0", "10", "100", "1000"])
ax[0].set_ylabel(r"rms error of $\ln x_0(t)$")
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(.55, 1.04), handlelength=2.2)
fig.tight_layout(rect=(0, 0, 1, .83), w_pad=.4)
fig.savefig(os.path.join(H, "..", "figures", "highdim.pdf")); fig.savefig("/tmp/hd/highdim.png", dpi=220)
