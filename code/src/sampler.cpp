// sampler.cpp -- one element of a high-dimensional linear system by importance-sampled walks.
// x' = A(t)x + b(t) on Z^d:  hopping rate kappa(1 + a e^{-t/T0}) to each neighbour, diagonal -V(x),
//   V = k0 sum x_i^2 + cp sum (x_i - x_{i+1})^2 + Delta [sum x_i odd].
// forced=0: x(0)=1, b=0.   forced=1: x(0)=0, b(t)=e^{g t} at every site.   Output: ln x_0(t).
// Walks (read from the output) are sampled by Metropolis with weight kappa^q a^{#decaying} f_t[nodes];
// ln x = ln f_t(empty walk) + int_0^kappa <q>/k dk by 10-point Gauss-Legendre, one thread per node.
// mode "walk": time integrated analytically.  mode "time": hop times sampled explicitly (a=0, forced=0 only).
// Usage: sampler walk|time d kappa k0 cp Delta t seconds seed [a T0 forced g]     or: sampler kernel-test
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <sys/resource.h>
using namespace std;
static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }

// ln f_t[y_0..y_q], real nodes: trapezoidal rule on a parabola through the real saddle point.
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
struct Hop { int h; bool dec; };  // h = 2*axis + (0|1); dec: decaying component of the hopping rate
struct Sim {
    int d; double k0, cp, De, t, kap, a, lam, g; bool walk, forced; mt19937_64 rng; uniform_real_distribution<double> U{0, 1};
    Kernel K; vector<int> x; vector<double> E, y;
    double r() { return U(rng); }
    void path(const vector<Hop>& h) {
        int q = h.size(); x.assign(d, 0); E.resize(q + 1); double s = 0; E[0] = 0;
        for (int j = 0; j < q; j++) { int i = h[j].h >> 1, o = x[i], w = o + ((h[j].h & 1) ? 1 : -1), p = x[(i + 1) % d], m = x[(i + d - 1) % d];
            s += k0 * (w * w - o * o) + cp * ((w - p) * (w - p) - (o - p) * (o - p) + (w - m) * (w - m) - (o - m) * (o - m));
            x[i] = w; E[j + 1] = -s - (((j + 1) & 1) ? De : 0); } }
    double lw(const vector<Hop>& h, const vector<double>& T) {
        path(h); int q = h.size();
        if (walk) { y = E; double L = 0; for (int j = 0; j < q; j++) { if (h[j].dec) L += lam; y[j + 1] += L; } if (forced) y.push_back(g + L); return K.lnf(y, t); }
        double A = 0, pt = 0; for (int j = 0; j < q; j++) { A += E[j] * (T[j] - pt); pt = T[j]; } return A + E[q] * (t - pt); }
    static int pairs(const vector<Hop>& h, vector<int>* o = nullptr) { int c = 0; for (size_t j = 0; j + 1 < h.size(); j++) if ((h[j].h ^ 1) == h[j + 1].h) { c++; if (o) o->push_back(j); } return c; }
    bool lab() { return a > 0 && r() < a / (1 + a); }
    void run(double sec, double& mean, double& err, double& moves, int& qmax) {
        vector<Hop> h, h2; vector<double> T, T2; vector<int> o; double L = lw(h, T), t0 = now(), kk = kap * (1 + a); qmax = 0; moves = 0;
        vector<double> blk; long per = 1024, c = 0; double acc = 0; blk.reserve(4096);
        while ((((long)moves) & 255) || now() - t0 < sec) {
            moves++; double u = r(), lr = 0; int q = h.size(); h2 = h; T2 = T; bool ok = true;
            if (u < .2) { Hop hop{(int)(r() * 2 * d), lab()}; int p;
                if (walk) p = r() * (q + 1); else { double s = t * r(); p = lower_bound(T.begin(), T.end(), s) - T.begin(); T2.insert(T2.begin() + p, s); lr += log(t / (q + 1)); }
                h2.insert(h2.begin() + p, hop); lr += log(kk * 2 * d); }
            else if (u < .4) { if (!q) ok = false; else { int p = r() * q; h2.erase(h2.begin() + p); if (!walk) { T2.erase(T2.begin() + p); lr -= log(t / q); } lr -= log(kk * 2 * d); } }
            else if (u < .6) { int hp = r() * 2 * d; Hop A{hp, lab()}, B{hp ^ 1, lab()}; int p;
                if (walk) { p = r() * (q + 1); h2.insert(h2.begin() + p, {A, B}); lr += log(q + 1.); }
                else { double s = t * r(); p = lower_bound(T.begin(), T.end(), s) - T.begin(); h2.insert(h2.begin() + p, {A, B}); path(h2);
                    double rp = max(1 / t, E[p] - E[p + 1]), gp = -log(1 - r()) / rp;   // gap proposed at the local energy scale
                    if (s + gp > t || (p < q && T[p] < s + gp)) ok = false; else { T2.insert(T2.begin() + p, s); T2.insert(T2.begin() + p + 1, s + gp); lr += log(t / rp) + rp * gp; } }
                if (ok) lr += log(kk * kk * 2 * d) - log((double)pairs(h2)); }
            else if (u < .8) { o.clear(); int n = pairs(h, &o); if (!n) ok = false; else { int p = o[(int)(r() * n)]; h2.erase(h2.begin() + p, h2.begin() + p + 2); lr = -log(kk * kk * 2 * d) + log((double)n);
                if (walk) lr -= log(q - 1.); else { path(h); double rp = max(1 / t, E[p] - E[p + 1]), gp = T[p + 1] - T[p]; T2.erase(T2.begin() + p, T2.begin() + p + 2); lr -= log(t / rp) + rp * gp; } } }
            else if (u < .9) { int i = q ? r() * q : 0, e = q ? r() * q : 0; if (q < 2 || i == e) ok = false; else swap(h2[i], h2[e]); }
            else if (walk) { if (!q || a == 0) { ok = q >= 2; if (ok) { int i = r() * (q - 1); swap(h2[i], h2[i + 1]); } } else h2[(int)(r() * q)].dec = lab(); }
            else { if (!q) ok = false; else { int p = r() * q; double lo = p ? T[p - 1] : 0, hi = p + 1 < q ? T[p + 1] : t; T2[p] = lo + (hi - lo) * r(); } }
            if (ok) { double L2 = lw(h2, T2); if (log(1 - r()) < lr + L2 - L) { h.swap(h2); T.swap(T2); L = L2; qmax = max(qmax, (int)h.size()); } }
            acc += h.size(); if (++c == per) { blk.push_back(acc / per); acc = 0; c = 0;
                if (blk.size() == 4096) { for (int j = 0; j < 2048; j++) blk[j] = (blk[2 * j] + blk[2 * j + 1]) / 2; blk.resize(2048); per *= 2; } } }
        size_t s0 = blk.size() / 5; int B = 32; size_t len = (blk.size() - s0) / B; vector<double> M(B, 0.); mean = 0;
        for (int k = 0; k < B; k++) { for (size_t j = 0; j < len; j++) M[k] += blk[s0 + k * len + j] / len; mean += M[k] / B; }
        double s = 0; for (double z : M) s += (z - mean) * (z - mean); err = sqrt(s / B / (B - 1)); }
};
int main(int c, char** A) {
    if (c > 1 && !strcmp(A[1], "kernel-test")) { Kernel K; mt19937_64 g(7); uniform_real_distribution<double> U(0, 1);
        for (int n = 0; n < 80; n++) { int q = U(g) * 50; double t = pow(10, -1 + 2 * U(g)), R = pow(10, -2 + 6 * U(g)); vector<double> y(q + 1);
            for (auto& e : y) e = U(g) < .3 ? 0 : -R * U(g); printf("%.17g %.17g", t, K.lnf(y, t)); for (double e : y) printf(" %.17g", e); puts(""); } return 0; }
    auto D = [&](int i, double def) { return c > i ? atof(A[i]) : def; };
    bool walk = !strcmp(A[1], "walk"); int d = atoi(A[2]); double kap = D(3, 1), sec = D(8, 5), a = D(10, 0), T0 = D(11, 1), g = D(13, 0); bool forced = D(12, 0) != 0; int seed = D(9, 1);
    if (!walk && (a > 0 || forced)) { fprintf(stderr, "time mode: constant A, no forcing\n"); return 2; }
    const double X[5] = {.1488743389816312, .4333953941292472, .6794095682990244, .8650633666889845, .9739065285171717}, W[5] = {.2955242247147529, .2692667193099963, .219086362515982, .1494513491505806, .0666713443086881};
    const int G = 10; vector<double> m(G), e(G), mv(G), ks(G), ws(G); vector<int> qm(G); vector<thread> th;
    for (int i = 0; i < 5; i++) { ks[2 * i] = kap * (1 + X[i]) / 2; ks[2 * i + 1] = kap * (1 - X[i]) / 2; ws[2 * i] = ws[2 * i + 1] = W[i] * kap / 2; }
    auto mk = [&](int i) { Sim s; s.d = d; s.k0 = D(4, 0); s.cp = D(5, 0); s.De = D(6, 0); s.t = D(7, 1); s.kap = ks[i]; s.a = a; s.lam = -1 / T0; s.g = g; s.walk = walk; s.forced = forced; s.rng.seed(i + 1000 * seed); return s; };
    Sim s0 = mk(0); s0.walk = true; double v = s0.lw({}, {}), s = 0, tot = 0; int Q = 0;
    for (int i = 0; i < G; i++) th.emplace_back([&, i] { Sim S = mk(i); S.run(sec, m[i], e[i], mv[i], qm[i]); });
    for (auto& z : th) z.join();
    for (int i = 0; i < G; i++) { v += ws[i] * m[i] / ks[i]; s += pow(ws[i] * e[i] / ks[i], 2); tot += mv[i]; Q = max(Q, qm[i]); }
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    double mb = ru.ru_maxrss / 1048576.0;
#else
    double mb = ru.ru_maxrss / 1024.0;
#endif
    printf("{\"mode\":\"%s\",\"lnx\":%.10g,\"err\":%.4g,\"moves\":%.4g,\"q_mean\":%.4g,\"q_max\":%d,\"rss_mib\":%.2f}\n", A[1], v, sqrt(s), tot, m[8], Q, mb);
}
