// crn.cpp -- rare-event probability of a stochastic reaction network by sampling walks (event sequences).
// P(target species reaches the threshold before t).  A walk is a sequence of reactions;
// its weight is prod a_r(x_{i-1}) * f_t[-a0(x_0),...,-a0(x_q)] * exp(-s g).
// Z(0)=1 (probability conservation); ln Z(smax) = -int_0^smax <g>_s ds;  P = Z(smax) <1(g=0)>_smax.
// Usage: crn model t target smax K seconds seed [time]
//   model: birth | bd | yeast (Daigle et al., J. Chem. Phys. 134, 044110 (2011)); K Gauss-Legendre nodes, one thread each, plus one at smax.
//   The bias acts on the path maximum M of the target species: g = max(0, target - M).
//   'time' runs the same sampler with the event times as explicit variables instead of divided differences.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>
using namespace std;
static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
struct Kernel {
    vector<double> iv;
    double lnf(const vector<double>& y, double t) {
        int q = (int)y.size() - 1; double hi = *max_element(y.begin(), y.end()); iv.resize(q + 1);
        double lo = hi + 0.999999 / t, up = hi + (q + 1.000001) / t, z = lo;
        for (int it = 0; it < 200; it++) {
            double f = -t, g1 = 0; for (double e : y) { double w = 1 / (z - e); f += w; g1 += w * w; }
            if (f > 0) lo = max(lo, z); else up = min(up, z);
            if (fabs(f) < 1e-9 * t || up - lo < 1e-14 * fabs(up)) break;
            double zn = z + f / g1; z = (zn > lo && zn < up) ? zn : (lo + up) / 2; }
        double lg = z * t, s2 = 0;
        for (int j = 0; j <= q; j++) { iv[j] = 1 / (z - y[j]); s2 += iv[j] * iv[j]; lg += log(iv[j]); }
        double sg = 1 / sqrt(s2), sum = 0; const double H = 0.22;
        for (int k = 0; k < 400; k++) {
            double Y = k * H, ar = -sg * Y * Y / 4, ai = sg * Y, pr = 1, pi = 0;
            for (int j = 0; j <= q; j++) { double a = 1 + ar * iv[j], c = ai * iv[j], n = pr * a - pi * c; pi = pr * c + pi * a; pr = n; }
            double m2 = pr * pr + pi * pi; if (!(m2 < 1e280)) break;
            double er = exp(ar * t), c = cos(ai * t) * er, s = sin(ai * t) * er;
            double wr = (c * pr + s * pi) / m2, wi = (s * pr - c * pi) / m2, term = wr - wi * Y / 2;
            sum += k ? 2 * term : term; if (er / sqrt(m2) * (1 + Y) < 1e-16) break; }
        return lg + log(sum * sg * H / (2 * M_PI));
    }
};
const int NS = 7, NR = 8;
struct Model {
    int nr, ns, tsp, target; array<int, NS> x0; int ch[NR][NS]; string name;
    void prop(const int* x, double* a) const {
        if (name == "birth") { a[0] = 0.7; }
        else if (name == "bd") { a[0] = 1; a[1] = 0.025 * x[0]; }
        else { a[0] = 0.0038; a[1] = 4e-4 * x[0]; a[2] = 0.042 * x[1] * x[0]; a[3] = 0.010 * x[2]; a[4] = 0.011 * x[2] * x[3];
               a[5] = 0.100 * x[4]; a[6] = 1.05e3 * x[6] * x[5]; a[7] = 3.21; }
    }
    Model(string n, int tg) : name(n), target(tg) {
        memset(ch, 0, sizeof ch); x0.fill(0);
        if (n == "birth") { nr = 1; ns = 1; tsp = 0; ch[0][0] = 1; }
        else if (n == "bd") { nr = 2; ns = 1; tsp = 0; x0[0] = 40; ch[0][0] = 1; ch[1][0] = -1; }
        else { nr = 8; ns = 7; tsp = 5; x0 = {50, 2, 0, 50, 0, 0, 0};
               int c[8][7] = {{1,0,0,0,0,0,0},{-1,0,0,0,0,0,0},{-1,0,1,0,0,0,0},{1,0,-1,0,0,0,0},{0,0,-1,-1,1,1,0},{0,0,0,0,-1,0,1},{0,0,0,1,0,-1,-1},{0,0,1,0,0,0,0}};
               memcpy(ch, c, sizeof c); }
    }
};
struct Chain {
    const Model& M; double t, s; mt19937_64 g; Kernel K; vector<int> r, rn; vector<double> y;
    double lw; int gd; bool ab;   // current log weight (without tilt), distance, absorbed
    Chain(const Model& m, double t_, double s_, unsigned long seed) : M(m), t(t_), s(s_), g(seed) { bool ok = eval(r, lw, gd, ab); (void)ok; }
    double U() { return uniform_real_distribution<double>(0, 1)(g); }
    bool eval(const vector<int>& w, double& L, int& dist, bool& absd) {
        int x[NS]; for (int i = 0; i < NS; i++) x[i] = M.x0[i];
        double a[NR]; y.clear(); L = 0; int mx = x[M.tsp];
        for (size_t i = 0; i <= w.size(); i++) {
            M.prop(x, a); double a0 = 0; for (int k = 0; k < M.nr; k++) a0 += a[k];
            y.push_back(-a0); if (i == w.size()) break;
            int c = w[i]; if (!(a[c] > 0)) return false; L += log(a[c]);
            for (int k = 0; k < M.ns; k++) x[k] += M.ch[c][k];
            mx = max(mx, x[M.tsp]); }
        absd = mx >= M.target; dist = absd ? 0 : M.target - mx; L += K.lnf(y, t); return true;
    }
    long acc = 0, tot = 0;
    void move() {
        int q = (int)r.size(); double u = U(), lr = 0; rn = r; tot++;
        if (u < 0.3) { int p = (int)(U() * (q + 1)), c = (int)(U() * M.nr); rn.insert(rn.begin() + p, c); lr = log((double)M.nr); }
        else if (u < 0.6) { if (!q) return; int p = (int)(U() * q); rn.erase(rn.begin() + p); lr = -log((double)M.nr); }
        else if (u < 0.7) { int p = (int)(U() * (q + 1)), c1 = (int)(U() * M.nr), c2 = (int)(U() * M.nr); rn.insert(rn.begin() + p, c2); rn.insert(rn.begin() + p, c1); lr = 2 * log((double)M.nr); }
        else if (u < 0.8) { if (q < 2) return; int p = (int)(U() * (q - 1)); rn.erase(rn.begin() + p, rn.begin() + p + 2); lr = -2 * log((double)M.nr); }
        else if (u < 0.9) { if (q < 2) return; int p = (int)(U() * (q - 1)); if (rn[p] == rn[p + 1]) return; swap(rn[p], rn[p + 1]); }
        else { if (!q) return; int p = (int)(U() * q); rn[p] = (int)(U() * M.nr); }
        double L; int d; bool a; if (!eval(rn, L, d, a)) return;
        if (log(U()) < L - lw - s * (d - gd) + lr) { r.swap(rn); lw = L; gd = d; ab = a; acc++; }
    }
};

// Same sampler with the event times as explicit variables (no divided differences).
struct TChain {
    const Model& M; double t, s; mt19937_64 g; vector<int> r, rn; vector<double> tm, tn, a0s;
    double lw; int gd; bool ab; long acc = 0, tot = 0;
    TChain(const Model& m, double t_, double s_, unsigned long seed) : M(m), t(t_), s(s_), g(seed) { eval(r, tm, lw, gd, ab); }
    double U() { return uniform_real_distribution<double>(0, 1)(g); }
    bool eval(const vector<int>& w, const vector<double>& T, double& L, int& dist, bool& absd) {
        int x[NS]; for (int i = 0; i < NS; i++) x[i] = M.x0[i];
        double a[NR], prev = 0; L = 0; int mx = x[M.tsp]; a0s.clear();
        for (size_t i = 0; i <= w.size(); i++) {
            M.prop(x, a); double a0 = 0; for (int k = 0; k < M.nr; k++) a0 += a[k];
            a0s.push_back(a0); double nx = i < w.size() ? T[i] : t; L -= a0 * (nx - prev); prev = nx; if (i == w.size()) break;
            int c = w[i]; if (!(a[c] > 0)) return false; L += log(a[c]);
            for (int k = 0; k < M.ns; k++) x[k] += M.ch[c][k];
            mx = max(mx, x[M.tsp]); }
        absd = mx >= M.target; dist = absd ? 0 : M.target - mx; return true;
    }
    void move() {
        int q = (int)r.size(); double u = U(), lr = 0; rn = r; tn = tm; tot++; int pp = -1; double dl = 0; bool pin = false, pdel = false;
        if (u < 0.25) { double x = U() * t; int p = (int)(lower_bound(tn.begin(), tn.end(), x) - tn.begin()); rn.insert(rn.begin() + p, (int)(U() * M.nr)); tn.insert(tn.begin() + p, x); lr = log(t * M.nr / (q + 1)); }
        else if (u < 0.5) { if (!q) return; int p = (int)(U() * q); rn.erase(rn.begin() + p); tn.erase(tn.begin() + p); lr = -log(t * M.nr / q); }
        else if (u < 0.6) { double x = U() * t; int p = (int)(lower_bound(tn.begin(), tn.end(), x) - tn.begin()); double nxt = p < q ? tn[p] : t;
            // provisional: insert first event, find the local rate, then draw the gap
            rn.insert(rn.begin() + p, (int)(U() * M.nr)); tn.insert(tn.begin() + p, x); double L0; int d0; bool a0b; if (!eval(rn, tn, L0, d0, a0b)) return;
            double lam = a0s[p + 1] + 1 / t; dl = -log(1 - U()) / lam; if (x + dl >= nxt) return;
            rn.insert(rn.begin() + p + 1, (int)(U() * M.nr)); tn.insert(tn.begin() + p + 1, x + dl);
            lr = log(t * M.nr * M.nr / (q + 1)) - log(lam) + lam * dl; }
        else if (u < 0.7) { if (q < 2) return; int p = (int)(U() * (q - 1)); double x = tn[p]; dl = tn[p + 1] - tn[p];
            double lam = a0s[p + 1] + 1 / t;   // a0s holds the current configuration's rates
            rn.erase(rn.begin() + p, rn.begin() + p + 2); tn.erase(tn.begin() + p, tn.begin() + p + 2);
            lr = -log(t * M.nr * M.nr / (q - 1)) + log(lam) - lam * dl; (void)x; }
        else if (u < 0.8) { if (q < 2) return; int p = (int)(U() * (q - 1)); if (rn[p] == rn[p + 1]) return; swap(rn[p], rn[p + 1]); }
        else if (u < 0.85) { if (!q) return; int p = (int)(U() * q); rn[p] = (int)(U() * M.nr); }
        else { if (!q) return; int p = (int)(U() * q); double lo = p ? tn[p - 1] : 0, hi = p + 1 < q ? tn[p + 1] : t; tn[p] = lo + U() * (hi - lo); }
        double L; int d; bool a; bool ok = eval(rn, tn, L, d, a);
        if (ok && log(U()) < L - lw - s * (d - gd) + lr) { r.swap(rn); tm.swap(tn); lw = L; gd = d; ab = a; acc++; }
        else eval(r, tm, L, d, a);   // restore a0s for the current configuration
    }
};
int main(int argc, char** argv) {
    if (argc < 8) { fprintf(stderr, "usage\n"); return 1; }
    string name = argv[1]; double t = atof(argv[2]); int target = atoi(argv[3]); double smax = atof(argv[4]); int K = atoi(argv[5]);
    double sec = atof(argv[6]); unsigned long seed = atol(argv[7]); bool timed = argc > 8 && string(argv[8]) == "time";
    Model M(name, target);
    // Gauss-Legendre nodes on [0, smax]
    vector<double> xs(K), ws(K);
    for (int i = 0; i < K; i++) { double z = cos(M_PI * (i + 0.75) / (K + 0.5)), pp = 1;
        for (int it = 0; it < 100; it++) { double p1 = 1, p2 = 0; for (int j = 1; j <= K; j++) { double p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j; }
            pp = K * (z * p1 - p2) / (z * z - 1); double dz = p1 / pp; z -= dz; if (fabs(dz) < 1e-15) break; }
        xs[i] = smax * (1 + z) / 2; ws[i] = smax / ((1 - z * z) * pp * pp); }
    vector<double> mg(K + 1), mq(K + 1), fa(K + 1), ar(K + 1), qmx(K + 1), mvs(K + 1); vector<thread> th;
    for (int i = 0; i <= K; i++) th.emplace_back([&, i] {
        double sv = i < K ? xs[i] : smax, t0 = now(); long n = 0; double sg = 0, sq = 0, sa = 0; int qm = 0;
        auto run = [&](auto& C) {
            while (true) { for (int k = 0; k < 200; k++) C.move();
                double el = now() - t0; if (el > sec) break;
                if (el > 0.25 * sec) { n++; sg += C.gd; sq += C.r.size(); sa += C.ab; qm = max(qm, (int)C.r.size()); } }
            mg[i] = sg / n; mq[i] = sq / n; fa[i] = sa / n; ar[i] = (double)C.acc / C.tot; qmx[i] = qm; mvs[i] = C.tot; };
        if (timed) { TChain C(M, t, sv, seed * 1000 + i); run(C); } else { Chain C(M, t, sv, seed * 1000 + i); run(C); } });
    for (auto& z : th) z.join();
    double lnZ = 0; for (int i = 0; i < K; i++) lnZ -= ws[i] * mg[i];
    for (int i = 0; i <= K; i++) fprintf(stderr, "s=%.3f <g>=%.3f <q>=%.1f qmax=%.0f abs=%.4f acc=%.3f\n", i < K ? xs[i] : smax, mg[i], mq[i], qmx[i], fa[i], ar[i]);
    double mv = 0; for (double v : mvs) mv += v;
    printf("{\"lnZ\": %.8f, \"frac\": %.6g, \"lnP\": %.8f, \"P\": %.6g, \"moves\": %.4g}\n", lnZ, fa[K], lnZ + log(fa[K]), exp(lnZ) * fa[K], mv);
}
