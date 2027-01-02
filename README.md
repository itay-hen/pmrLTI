# pmrLTI: selected outputs of high-dimensional linear differential equations by walk sums

Code and data for the paper "Memory-efficient solution of high-dimensional linear differential
equations by walk sums" by Amir Kalev and Itay Hen.

```
code/src/walker_v25.cpp    walk enumeration with certificates (log-domain certificate bounds)
code/src/walker.cpp        earlier build of the same program, used for the reported timings
code/src/sampler.cpp       Monte Carlo sampler of walks (analytic or explicitly sampled hop times)
code/src/guided_*.cpp      guided continuous-time simulations used for comparison
code/src/crn.cpp           walk sampler for reaction networks (rare-event probabilities; yeast polarization model)
code/src/ssa_yeast.cpp     direct stochastic simulation of the yeast polarization model
code/src/seqwalk.cpp       one transition probability of DNA sequence evolution with CpG-dependent rates
code/src/mkcsr.cpp         converts an edge list of a real graph to the walker's format (A = -(1+delta) D + W)
code/python/               harness, dense and high-precision references, formula checks, baselines
tests/                     deterministic tests against dense references
bench/                     benchmark drivers and figure scripts
data/                      results (*.json) and run logs (*.log)
figures/                   generated figures
```

## Build

```bash
g++ -O3 -march=native -std=c++17 -o code/walker code/src/walker.cpp
g++ -O3 -march=native -std=c++17 -o code/walker_v25 code/src/walker_v25.cpp
mkdir -p code/bin
g++ -O3 -std=c++17 -o code/bin/mkcsr code/src/mkcsr.cpp    # gzcat edges.txt.gz | code/bin/mkcsr delta graph.csr graph.meta
for f in sampler guided_barrier guided_trial crn ssa_yeast seqwalk; do g++ -O3 -march=native -std=c++17 -pthread -o code/bin/$f code/src/$f.cpp; done
pip install numpy scipy mpmath matplotlib pytest
```

## Check

```bash
python3 -m pytest -q tests                                   # 46 tests; uses code/walker
python3 tests/check_certificate_v25.py code/walker_v25       # certificate arithmetic of walker_v25
(cd code/python && python3 verify_formulas.py)               # 31 formula checks
python3 code/python/verify_theory.py                         # off-diagonal series, time-dependent formulas, identities
python3 code/python/verify_local.py                          # local-truncation bounds
```

To run the tests with `walker_v25`, copy it to `code/walker` first.

## Results in the paper

| Result | Script | Data |
|---|---|---|
| Certificate against observed error (Fig. 2) | `bench/bench_accuracy.py` | `bench_accuracy.json` |
| Kernel rounding | `tests/kernel_long_grid.py` | `kernel_long_grid.json` |
| Memory and time against N (Fig. 3) | `bench/bench_scaling.py`, `bench/bench_scaling_globals.py` | `bench_scaling.json` |
| Stiffness | `bench/bench_stiff.py`, `bench/bench_stiff_local.py` | `bench_stiff.json`, `bench_stiff_local_idle.json` |
| Many inputs and times | `bench/bench_batch.py`, `bench/bench_io.py` | `bench_batch.json`, `bench_io.json` |
| Comparison with local truncation | `bench/bench_crossover_v2.py` (`DIST_R=3`), `bench/bench_ensemble.py`, `bench/bench_timing_repeat.py`, `bench/bench_crossover.py` (no distance map) | `bench_crossover_v2_r3.json`, `bench_ensemble.json`, `bench_timing_repeat.json`, `bench_crossover.json` |
| Two real social networks | `code/src/mkcsr.cpp`, `bench/bench_realgraph.py`, `bench/bench_realgraph_ball.py`, `bench/bench_ensemble_krylov.py`, `bench/bench_stiff_krylov.py`, `code/python/lanczos_ref.py` | `realgraph.json` |
| Sampling in up to 200 dimensions (Fig. 4) | `bench/bench_highdim.py code/bin`, `bench/refresh_highdim_v25.py` | `highdim_v25.json` (sampler runs: `highdim.json`) |
| One matrix element for DNA evolution with CpG-dependent rates | `bench/dna_em.py`, `bench/dna_lr.py`, `code/python/dna_exact.py`, `code/python/dna_exact_sparse.py` | `dna_human_chimp.txt`, `dna_human_chimp.json` |
| Rare events in the yeast polarization model (not in the paper) | `bench/bench_yeast.py code/bin data/yeast.json`, `code/bin/ssa_yeast` | `yeast.json` |
| Unfavorable regimes | `bench/bench_hard.py`, `bench/bench_nonnormal.py` | `bench_hard_grid_osc_chain.json`, `bench_nonnormal.json` |

`bench/make_figures.py` redraws Figs. 2 and 3 (`figures/fig_certificate.pdf`, `figures/fig_scaling.pdf`). Fig. 4 is
`figures/highdim_v25.pdf` and is redrawn by

```bash
python3 bench/refresh_highdim_v25.py data/highdim.json data/highdim_v25.json figures/highdim_v25.pdf
```

`bench/queue*.sh` are the sequential queues used for the reported runs (one benchmark at a time). Several
benchmarks take hours. Set `PMR_SCRATCH` to a scratch directory for exported matrices. All scripts pin
numerical libraries to one thread; every method runs in its own process and reports its own peak resident
memory.

## Notes on the data

* `bench_scaling.json`: walker and ball records come from `bench_scaling.py` (grid sizes) and
  `bench_scaling_globals.py` (networks 2^20..2^64); all global-baseline records come from the second script,
  which loads the exported matrix in blocks of 2^16 rows so that the loader adds no N-sized temporaries.
  An earlier loader built full-size temporaries; those numbers were discarded.
* The grid model hashes centered coordinates, so the neighborhood of the central sensor is identical for
  every L. An earlier version hashed global indices; all grid results reported were produced after the change.
* `bench_crossover.json` is the union of `bench_crossover_part1.json` and `bench_crossover_K8l020_K16_grid.json`
  (the run was done in two parts); `bench_crossover_extra.json` supersedes the deg-32, μ=0.57, 1e-4 entry.
* `bench_crossover_v2_r3.json`: the first
  adaptive run of the deg-16, μ=0.57, 1e-5 entry was stopped by hand after 1.5 h (Jacobi iterating at the
  rounding floor; fixed with a stagnation test) and rerun; the noncollocated study was restarted once after a
  bug in its peak estimate (zero estimate gave a zero target). Both are recorded in `data/run_all.log`.
* Runs that were not performed are recorded with `"status": "not run"` and a reason; nothing is extrapolated.
* Walker JSON prints a certificate of 1e308 when a traversal was aborted by its time limit (no certificate).
* Double-precision range (added 2026-12-08). Walk weights, divided differences and subtree bounds are plain
  doubles, so on deep walks (hundreds of steps) with large weights one factor can underflow or overflow while
  the product is representable. The walker now (i) recomputes a subtree bound in the log domain whenever one
  of its factors is below DBL_MIN, so a subtree is never pruned on an underflowed bound; (ii) adds to the
  certificate a bound on any contribution lost to an underflowed divided difference (|coef| min(DBL_MIN,
  t^r/r!) e^{c0 t}, when above ~1e-292); and (iii) aborts with `abort_reason` "range: ..." on a non-finite
  walk weight or divided difference instead of printing NaN. `stats` reports `range_bound_fixes`,
  `range_loss_events` and `range_loss_max`. None of these fire in any archived run (walk depth <= 17); on
  weighted chains of length 600 that previously returned 0 or NaN, the certificate now bounds the error or the
  run aborts.

## Walker spec format

```
model grid L=1001 k0=1 ak=0.5 l0=8 al=0.5 C0=1 aC=0.5 [sC=decades] seed=1
model permnet nbits=64 K=8 g0=1 ag=0.5 l0=20 al=0.5 C0=1 aC=0.5 seed=7
model csr file=A.bin [complex=1]
times dt=0.05 T=100
sensor <row> <state> <re> [im]
source <col> <state> <re> [im]
pattern kernel                 # impulse kernel / zero-input response
pattern step 0 0               # appended node 0
pattern ramp 0 0 0 0           # appended nodes 0,0
pattern cos+ 0 3               # appended node 3i
Q 600                          # hard depth cap
tau 1e-10                      # subtree pruning threshold
mode auto|uniform|horizon|none # certificate forms
dist none|analytic|bfs R       # distance lower bounds for pruning
timelimit 3600
```
Output: JSON with outputs on the grid (re, im, sum of absolute contributions), the a posteriori
certificates (`homogeneous` for kernel/zero-input, `forced_per_unit_input` for forced responses),
traversal statistics, memory breakdown and timings.

Other commands: `walker export-csr spec out.bin`, `walker export-ball spec R out.bin` (augmented solver
format), `walker local spec R [budget]` (certified ball: principal submatrix on the BFS ball, Taylor
integration; with `budget` > 0 the time truncation is certified to that absolute error per output, otherwise
terms are added to roundoff), `walker adaptive spec target [spatial_fraction=0.9] [f|h] [maxnodes]` (adaptive
certified local truncation, Proposition 3 of the paper), `walker neighbors spec node` (in-edges of a state).

## Environment used for the reported numbers
See `data/*.json` field `machine`: Intel Xeon @ 2.80 GHz (2 vCPUs, all runs single-threaded), 7.7 GB RAM,
Linux 6.18, g++ 13.3.0 (-O3 -march=native), Python 3.13, NumPy 2.5.3, SciPy 1.18.1.
