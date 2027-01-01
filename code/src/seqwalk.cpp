// seqwalk.cpp -- one transition probability P(x -> y; t) of sequence evolution with neighbour-dependent rates.
// State: a DNA sequence of L sites (4^L states).  Substitution a->b at a site has rate pi_b * (kappa if transition else 1),
// times lambda for C->T in a CpG and for G->A in a CpG.  A walk is an ordered list of substitutions from x to y;
// weight = prod rates * f_t[-R_0..-R_q] (mode walk) or with explicit event times (mode time).
// Output: expected event counts and exposures (EM statistics), scores, and thermodynamic integration over lambda.
// Usage: seqwalk file L t kappa lambda seconds seed mode [K lam0]   (K>0: integrate lambda from lam0 to lambda with K nodes)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
        double sg = 1 / sqrt(s2), sum = 0; const double H = 0.22, cv = min(0.25, 1 / (sg * t));   // flatter parabola for many nodes
        for (int k = 0; k < 4000; k++) {
            double Y = k * H, ar = -sg * cv * Y * Y, ai = sg * Y, pr = 1, pi = 0;
            for (int j = 0; j <= q; j++) { double a = 1 + ar * iv[j], c = ai * iv[j], n = pr * a - pi * c; pi = pr * c + pi * a; pr = n; }
            double m2 = pr * pr + pi * pi; if (!(m2 < 1e280)) break;
            double er = exp(ar * t), c = cos(ai * t) * er, s = sin(ai * t) * er;
            double wr = (c * pr + s * pi) / m2, wi = (s * pr - c * pi) / m2, term = wr - wi * 2 * cv * Y;
            sum += k ? 2 * term : term; if (er / sqrt(m2) * (1 + Y) < 1e-16) break; }
        return lg + log(sum * sg * H / (2 * M_PI));
    }
};
static int code(char c) { return c == 'A' ? 0 : c == 'C' ? 1 : c == 'G' ? 2 : 3; }   // A C G T ; transitions A<->G, C<->T
static bool isTs(int a, int b) { return (a ^ b) == 2; }
struct Model { int L; vector<int> x, y; double t, kappa, lam, pi[4], e[4], cc; // e[a]: base exit rate; cc: CpG extra rate unit
    void setup() { for (int a = 0; a < 4; a++) { e[a] = 0; for (int b = 0; b < 4; b++) if (b != a) e[a] += pi[b] * (isTs(a, b) ? kappa : 1); }
        cc = kappa * (pi[3] + pi[0]); } };
struct Ev { int site, b; };
struct Stats { double n = 0, ntv = 0, nts = 0, ncp = 0, Etv = 0, Ets = 0, Ecp = 0, q = 0, lw = 0; };
struct Chain {
    const Model& M; bool timed; mt19937_64 g; Kernel K; vector<Ev> w, wn; vector<double> tm, tn; vector<int> s;
    vector<double> nod, Rk, ncgk, tsk, tvk; double lw; int cnt[3]; // event counts tv, ts, cpg
    double lam;
    Chain(const Model& m, bool td, double lam_, unsigned long seed) : M(m), timed(td), g(seed), s(m.x), lam(lam_) {
        vector<int> d; for (int i = 0; i < M.L; i++) if (M.x[i] != M.y[i]) d.push_back(i);
        shuffle(d.begin(), d.end(), g); for (int i : d) w.push_back({i, M.y[i]});
        if (timed) { for (size_t k = 0; k < w.size(); k++) tm.push_back(U() * M.t); sort(tm.begin(), tm.end()); }
        if (!eval(w, tm, lw)) { fprintf(stderr, "bad init\n"); exit(1); } }
    double U() { return uniform_real_distribution<double>(0, 1)(g); }
    // evaluate a walk on the working sequence s (restored on exit)
    bool eval(const vector<Ev>& W, const vector<double>& T, double& L) {
        double R0 = 0; int ncg = 0; double tsx = 0, tvx = 0;
        // composition part and CpG count of x are precomputed lazily
        static thread_local int cachedL = -1; static thread_local double cts, ctv; static thread_local int cncg;
        if (cachedL != M.L) { cts = 0; ctv = 0; cncg = 0; for (int i = 0; i < M.L; i++) { int a = M.x[i]; cts += M.pi[a ^ 2]; ctv += 1 - M.pi[a] - M.pi[a ^ 2];
                if (i + 1 < M.L && a == 1 && M.x[i + 1] == 2) cncg++; } cachedL = M.L; }
        tsx = cts; tvx = ctv; ncg = cncg; (void)R0;
        nod.clear(); Rk.clear(); ncgk.clear(); tsk.clear(); tvk.clear(); L = 0; cnt[0] = cnt[1] = cnt[2] = 0; bool ok = true; size_t done = 0; int mism = 0;
        auto push = [&] { double R = tvx + M.kappa * tsx + (lam - 1) * M.cc * ncg; Rk.push_back(R); nod.push_back(-R); ncgk.push_back(ncg); tsk.push_back(tsx); tvk.push_back(tvx); };
        push();
        for (; done < W.size(); done++) { int i = W[done].site, b = W[done].b, a = s[i]; if (a == b) { ok = false; break; }
            bool ts = isTs(a, b); bool cp = (a == 1 && b == 3 && i + 1 < M.L && s[i + 1] == 2) || (a == 2 && b == 0 && i > 0 && s[i - 1] == 1);
            L += log(M.pi[b] * (ts ? M.kappa : 1) * (cp ? lam : 1)); cnt[cp ? 2 : ts ? 1 : 0]++;
            if (i + 1 < M.L && a == 1 && s[i + 1] == 2) ncg--; if (i > 0 && a == 2 && s[i - 1] == 1) ncg--;
            tsx += M.pi[b ^ 2] - M.pi[a ^ 2]; tvx += (1 - M.pi[b] - M.pi[b ^ 2]) - (1 - M.pi[a] - M.pi[a ^ 2]);
            s[i] = b;
            if (i + 1 < M.L && b == 1 && s[i + 1] == 2) ncg++; if (i > 0 && b == 2 && s[i - 1] == 1) ncg++;
            push(); }
        if (ok) for (size_t k = 0; k < W.size(); k++) if (s[W[k].site] != M.y[W[k].site]) { mism = 1; break; }
        for (size_t k = 0; k < done && k < W.size(); k++) s[W[k].site] = M.x[W[k].site];
        if (done < W.size()) s[W[done].site] = M.x[W[done].site];
        if (!ok || mism) return false;
        if (timed) { double prev = 0; for (size_t k = 0; k <= W.size(); k++) { double nx = k < W.size() ? T[k] : M.t; L -= Rk[k] * (nx - prev); prev = nx; } }
        else L += K.lnf(nod, M.t);
        return true;
    }
    long acc = 0, tot = 0;
    void move() {
        int q = (int)w.size(); double u = U(), lr = 0; wn = w; tn = tm; tot++;
        auto before = [&](int i, int p) { int c = M.x[i]; for (int k = 0; k < p; k++) if (w[k].site == i) c = w[k].b; return c; };
        auto gap = [&](const vector<double>& T, int r) { double lo = r ? T[r - 1] : 0, hi = r < (int)T.size() ? T[r] : M.t; return make_pair(lo, hi); };
        if (u < 0.15) {          // insert a detour at one site: c->b in slot a and b->c in slot b2 >= a, no event at that site in between
            int a = (int)(U() * (q + 1)), b2 = (int)(U() * (q + 1)), i = (int)(U() * M.L); if (a > b2) swap(a, b2);
            for (int k = a; k < b2; k++) if (w[k].site == i) return;
            int c = before(i, a), b = (c + 1 + (int)(U() * 3)) & 3;
            wn.insert(wn.begin() + b2, {i, c}); wn.insert(wn.begin() + a, {i, b});
            lr = log(3.0 * M.L) - log(q + 2.0) + 2 * log(q + 1.0) - (a == b2 ? 0 : log(2.0));
            if (timed) { auto ga = gap(tm, a), gb = gap(tm, b2); double t1 = ga.first + U() * (ga.second - ga.first), t2 = gb.first + U() * (gb.second - gb.first); if (a == b2 && t1 > t2) swap(t1, t2);
                tn.insert(tn.begin() + b2, t2); tn.insert(tn.begin() + a, t1); lr += log((ga.second - ga.first) * (gb.second - gb.first)) - (a == b2 ? log(2.0) : 0); } }
        else if (u < 0.3) {      // delete a detour: an event and the next event at its site, if that one restores the base
            if (q < 2) return; int p = (int)(U() * q), i = w[p].site, nx = -1; for (int k = p + 1; k < q; k++) if (w[k].site == i) { nx = k; break; } if (nx < 0) return;
            if (w[nx].b != before(i, p)) return; int a = p, b2 = nx - 1, q0 = q - 2;
            wn.erase(wn.begin() + nx); wn.erase(wn.begin() + p);
            lr = -(log(3.0 * M.L) - log(q0 + 2.0) + 2 * log(q0 + 1.0) - (a == b2 ? 0 : log(2.0)));
            if (timed) { tn.erase(tn.begin() + nx); tn.erase(tn.begin() + p); auto ga = gap(tn, a), gb = gap(tn, b2);
                lr -= log((ga.second - ga.first) * (gb.second - gb.first)) - (a == b2 ? log(2.0) : 0); } }
        else if (u < 0.4) {      // split c->d into c->b and b->d, the new event placed in any slot not across an event at that site
            if (!q) return; int p = (int)(U() * q), i = w[p].site, c = before(i, p), d = w[p].b, r = (int)(U() * (q + 1));
            int b; do b = (int)(U() * 4); while (b == c || b == d);
            if (r <= p) { for (int k = r; k < p; k++) if (w[k].site == i) return; wn.insert(wn.begin() + r, {i, b}); }
            else { for (int k = p + 1; k < r; k++) if (w[k].site == i) return; wn[p].b = b; wn.insert(wn.begin() + r, {i, d}); }
            lr = log((double)q);
            if (timed) { auto g = gap(tm, r); tn.insert(tn.begin() + r, g.first + U() * (g.second - g.first)); lr += log(g.second - g.first); } }
        else if (u < 0.5) {      // merge an event with the next one at its site (c->b, b->d, d != c) into c->d, keeping either position
            if (q < 2) return; int p = (int)(U() * q), i = w[p].site, nx = -1; for (int k = p + 1; k < q; k++) if (w[k].site == i) { nx = k; break; } if (nx < 0) return;
            int c = before(i, p), d = w[nx].b; if (d == c) return; int r;
            if (U() < 0.5) { wn.erase(wn.begin() + p); r = p; } else { wn[p].b = d; wn.erase(wn.begin() + nx); r = nx; }
            lr = -log(q - 1.0);
            if (timed) { tn.erase(tn.begin() + r); auto g = gap(tn, r); lr -= log(g.second - g.first); } }
        else if (u < 0.6) {      // exchange adjacent events at different sites
            if (q < 2) return; int p = (int)(U() * (q - 1)); if (w[p].site == w[p + 1].site) return; swap(wn[p], wn[p + 1]); }
        else if (u < 0.85) {     // move one event to another position, not across an event at its own site (times keep their slots)
            if (q < 2) return; int p = (int)(U() * q), r = (int)(U() * (q - 1)); if (r >= p) r++;
            int lo = min(p, r), hi = max(p, r); for (int k = lo; k <= hi; k++) if (k != p && w[k].site == w[p].site) return;
            if (r > p) rotate(wn.begin() + p, wn.begin() + p + 1, wn.begin() + r + 1); else rotate(wn.begin() + r, wn.begin() + p, wn.begin() + p + 1); }
        else if (u < 0.9 || !timed) {  // relabel an intermediate base
            if (!q) return; int p = (int)(U() * q), i = w[p].site; int nx = -1; for (int k = p + 1; k < q; k++) if (w[k].site == i) { nx = k; break; } if (nx < 0) return;
            int c = M.x[i]; for (int k = 0; k < p; k++) if (w[k].site == i) c = w[k].b; int d = w[nx].b, b = (int)(U() * 4); if (b == c || b == d || b == w[p].b) return; wn[p].b = b; }
        else { if (!q) return; int p = (int)(U() * q); double lo = p ? tm[p - 1] : 0, hi = p + 1 < q ? tm[p + 1] : M.t; tn[p] = lo + U() * (hi - lo); }
        double L; if (!eval(wn, tn, L)) { double d; eval(w, tm, d); return; }
        if (log(U()) < L - lw + lr) { w.swap(wn); tm.swap(tn); lw = L; acc++; } else { double d; eval(w, tm, d); }
    }
    // accumulate EM statistics for the current walk (eval arrays hold the current walk)
    void measure(Stats& S) {
        int q = (int)w.size(); S.n++; S.ntv += cnt[0]; S.nts += cnt[1]; S.ncp += cnt[2]; S.q += q; S.lw += lw;
        if (timed) { double prev = 0; for (int k = 0; k <= q; k++) { double nx = k < q ? tm[k] : M.t, tau = nx - prev; prev = nx;
                S.Etv += tau * tvk[k]; S.Ets += tau * tsk[k]; S.Ecp += tau * ncgk[k]; } }
        else { double l0 = K.lnf(nod, M.t); vector<double> z = nod; z.push_back(0);
            for (int k = 0; k <= q; k++) { z[q + 1] = nod[k]; double tau = exp(K.lnf(z, M.t) - l0);
                S.Etv += tau * tvk[k]; S.Ets += tau * tsk[k]; S.Ecp += tau * ncgk[k]; } }
    }
};
int main(int argc, char** argv) {
    if (argc < 9) { fprintf(stderr, "usage\n"); return 1; }
    ifstream in(argv[1]); string sx, sy; in >> sx >> sy; Model M; M.L = atoi(argv[2]); M.t = atof(argv[3]); M.kappa = atof(argv[4]); M.lam = atof(argv[5]);
    double sec = atof(argv[6]); unsigned long seed = atol(argv[7]); bool timed = string(argv[8]) == "time"; int K = argc > 9 ? atoi(argv[9]) : 0; double lam0 = argc > 10 ? atof(argv[10]) : 1;
    for (int i = 0; i < M.L; i++) { M.x.push_back(code(sx[i])); M.y.push_back(code(sy[i])); }
    double c[4] = {0, 0, 0, 0}; for (int i = 0; i < M.L; i++) { c[M.x[i]]++; c[M.y[i]]++; } for (int a = 0; a < 4; a++) M.pi[a] = c[a] / (2.0 * M.L);
    M.setup();
    int nch = K > 0 ? K : 8; vector<double> ls(nch, M.lam), wt(nch, 1);
    if (K > 0) for (int i = 0; i < K; i++) { double z = cos(M_PI * (i + 0.75) / (K + 0.5)), pp = 1;   // Gauss-Legendre in ln(lambda)
        for (int it = 0; it < 100; it++) { double p1 = 1, p2 = 0; for (int j = 1; j <= K; j++) { double p3 = p2; p2 = p1; p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j; }
            pp = K * (z * p1 - p2) / (z * z - 1); double dz = p1 / pp; z -= dz; if (fabs(dz) < 1e-15) break; }
        double a = log(lam0), b = log(M.lam); ls[i] = exp(a + (b - a) * (1 + z) / 2); wt[i] = (b - a) / ((1 - z * z) * pp * pp); }
    vector<Stats> St(nch); vector<double> ar(nch), mv(nch); vector<thread> th;
    for (int i = 0; i < nch; i++) th.emplace_back([&, i] { Chain C(M, timed, ls[i], seed * 1000 + i); double t0 = now();
        const int every = timed ? 50 : max(50, 4 * (int)C.w.size());   // fixed: an interval that follows the walk length biases the averages
        while (true) { for (int k = 0; k < every; k++) C.move(); double el = now() - t0; if (el > sec) break; if (el > 0.2 * sec) C.measure(St[i]); }
        ar[i] = (double)C.acc / C.tot; mv[i] = C.tot; });
    for (auto& z : th) z.join();
    double dl = 0; printf("{\"chains\": [");
    for (int i = 0; i < nch; i++) { Stats& S = St[i]; double n = S.n;
        // score wrt ln(lambda): <n_cpg> - lambda * cc * <E_cpg>
        double sc = S.ncp / n - ls[i] * M.cc * S.Ecp / n; dl += wt[i] * sc;
        printf("%s{\"lam\": %.6g, \"ntv\": %.5f, \"nts\": %.5f, \"ncp\": %.5f, \"Etv\": %.6f, \"Ets\": %.6f, \"Ecp\": %.6f, \"q\": %.3f, \"score_lnlam\": %.5f, \"acc\": %.3f, \"moves\": %.3g}",
               i ? ", " : "", ls[i], S.ntv / n, S.nts / n, S.ncp / n, S.Etv / n, S.Ets / n, S.Ecp / n, S.q / n, sc, ar[i], mv[i]); }
    printf("], \"cc\": %.8f, \"pi\": [%.6f, %.6f, %.6f, %.6f], \"dlnP\": %.6f}\n", M.cc, M.pi[0], M.pi[1], M.pi[2], M.pi[3], K > 0 ? dl : 0.0);
}
