"""Recompute lattice reference values and redraw Fig. 4, using saved sampler runs."""
import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/python"))
from highdim_exact import exact, lumped


def reference(group, row, caps):
    if group != "td":
        return exact(row["d"], row["kappa"], row["k0"], row["Delta"], row["t"], m=caps)

    H, diag, origin = lumped(50, 0.4, 4, 200, caps)
    a, decay, forced, g = (row[k] for k in ("a", "T0", "forced", "g"))

    def rhs(t, y):
        return (1 + a * np.exp(-t / decay)) * (H @ y) + diag * y + (np.exp(g * t) if forced else 0)

    y0 = np.zeros(len(diag)) if forced else np.ones(len(diag))
    sol = solve_ivp(rhs, (0, 1), y0, method="DOP853", t_eval=[1], rtol=1e-11, atol=1e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    return float(np.log(sol.y[origin, -1]))


def refresh(data):
    for group in ("stiff", "dim", "td"):
        for row in data[group]:
            if group == "td":
                caps = (28, 8, 3, 2, 1)
                expanded = (32, 10, 4, 2, 1)
            else:
                if row["d"] >= 150:
                    caps = (60, 14, 5, 2, 1)
                elif row["Delta"] < 30:
                    caps = (38, 12, 5, 2, 1)
                else:
                    caps = (34, 10, 4, 2, 1)
                expanded = (caps[0] + 4, caps[1] + 2, caps[2] + 1, 3, 2, 1)
            logx = reference(group, row, caps)
            check = reference(group, row, expanded)
            if abs(logx - check) >= 1e-6:
                raise ValueError((group, row.get("name", row.get("Delta")), logx, check))
            row.update(reference_v24=row["exact"], exact=logx, reference_caps=caps,
                       check_caps=expanded, reference_check=check)


def plot(data, output):
    methods = [
        ("walk", "walks, $f_t$ (this work)", "#0072B2", "o", "-"),
        ("time", "walks, sampled hop times", "#D55E00", "s", "--"),
        ("guided_barrier", "guided simulation (barrier)", "#009E73", "^", ":"),
        ("guided_trial", "guided simulation (trial fn.)", "#CC79A7", "v", "-."),
    ]
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0), sharey=True)
    for ax, group, key, label in zip(
            axes, ("stiff", "dim"), ("Delta", "d"),
            (r"barrier $\Delta$ ($d=50$)", r"dimension $d$ ($\Delta=1000$)")):
        rows = data[group]
        xs = [max(row[key], 1) for row in rows]
        for method, name, color, marker, line in methods:
            ys = [math.sqrt(sum((r["lnx"] - row["exact"])**2 for r in row["runs"][method]) /
                            len(row["runs"][method])) for row in rows]
            ax.plot(xs, [min(y, 3) for y in ys], line, color=color, lw=1.2,
                    marker=marker, ms=3.5, mec="white", mew=.5, label=name,
                    zorder=3 if method == "walk" else 2)
        ax.set(xscale="log", yscale="log", ylim=(3e-5, 4.2), xlabel=label)
        ax.grid(alpha=.25, lw=.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_xticks([1, 10, 100, 1000], ["0", "10", "100", "1000"])
    axes[0].set_ylabel(r"rms error of $\ln x_0(t)$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False, fontsize=6.3, bbox_to_anchor=(.55, 1.04), handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, .83), w_pad=.4)
    fig.savefig(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="original data/highdim.json")
    parser.add_argument("output_data", type=Path)
    parser.add_argument("output_figure", type=Path)
    args = parser.parse_args()
    if args.output_data.exists() or args.output_figure.exists():
        parser.error("choose new paths for the reference data and figure")
    data = json.loads(args.record.read_text())
    refresh(data)
    with args.output_data.open("x") as stream:
        json.dump(data, stream, indent=1)
        stream.write("\n")
    plot(data, args.output_figure)
