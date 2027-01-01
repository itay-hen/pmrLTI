// mkcsr: read an undirected edge list (SNAP format, '#' comments) on stdin, write the walker CSR of
// A = -(1+delta) D + W  (W adjacency, D degrees).  Usage: gzcat edges.gz | mkcsr delta out.csr out.meta
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>
using namespace std;
int main(int argc, char** argv) {
    double delta = atof(argv[1]); vector<uint32_t> a, b; unordered_map<uint64_t, uint32_t> id; id.reserve(1 << 23);
    char line[256]; auto get = [&](uint64_t x) { auto it = id.find(x); if (it != id.end()) return it->second; uint32_t k = id.size(); id[x] = k; return k; };
    while (fgets(line, sizeof line, stdin)) { if (line[0] == '#') continue; char* e; uint64_t u = strtoull(line, &e, 10), v = strtoull(e, &e, 10); if (u == v) continue;
        uint32_t x = get(u), y = get(v); a.push_back(x); b.push_back(y); a.push_back(y); b.push_back(x); }
    uint64_t n = id.size(), m = a.size(); vector<uint64_t> rp(n + 1, 0); for (uint64_t k = 0; k < m; k++) rp[a[k] + 1]++;
    for (uint64_t i = 0; i < n; i++) rp[i + 1] += rp[i];
    vector<uint32_t> ci(m); { vector<uint64_t> pos(rp.begin(), rp.end() - 1); for (uint64_t k = 0; k < m; k++) ci[pos[a[k]]++] = b[k]; }
    vector<uint32_t>().swap(a); vector<uint32_t>().swap(b);
    // sort and deduplicate each row
    vector<uint64_t> rp2(n + 1, 0); uint64_t w = 0;
    for (uint64_t i = 0; i < n; i++) { sort(ci.begin() + rp[i], ci.begin() + rp[i + 1]); uint64_t s = w; for (uint64_t p = rp[i]; p < rp[i + 1]; p++) if (p == rp[i] || ci[p] != ci[p - 1]) ci[w++] = ci[p]; rp2[i] = s; }
    rp2[n] = w; ci.resize(w);
    vector<double> d(n); uint64_t dmax = 0; for (uint64_t i = 0; i < n; i++) { uint64_t g = rp2[i + 1] - rp2[i]; d[i] = -(1 + delta) * (double)g; dmax = max(dmax, g); }
    FILE* f = fopen(argv[2], "wb"); fwrite("PMRCSR1\0", 1, 8, f); int64_t isc = 0; fwrite(&n, 8, 1, f); fwrite(&w, 8, 1, f); fwrite(&isc, 8, 1, f);
    fwrite(d.data(), 8, n, f); fwrite(rp2.data(), 8, n + 1, f); fwrite(ci.data(), 4, w, f);
    { vector<double> one(1 << 20, 1.0); for (uint64_t k = 0; k < w; k += one.size()) fwrite(one.data(), 8, min<uint64_t>(one.size(), w - k), f); } fclose(f);
    // meta: n, nnz, max degree, and a sample of nodes by degree rank
    vector<uint32_t> ord(n); for (uint64_t i = 0; i < n; i++) ord[i] = i; 
    auto deg = [&](uint32_t i) { return rp2[i + 1] - rp2[i]; };
    sort(ord.begin(), ord.end(), [&](uint32_t x, uint32_t y) { return deg(x) < deg(y) || (deg(x) == deg(y) && x < y); });
    FILE* g = fopen(argv[3], "w"); fprintf(g, "{\"n\": %llu, \"nnz\": %llu, \"max_degree\": %llu, \"quantile_nodes\": {", (unsigned long long)n, (unsigned long long)w, (unsigned long long)dmax);
    const double qs[] = {0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999}; for (int k = 0; k < 7; k++) { uint32_t v = ord[(uint64_t)(qs[k] * (n - 1))]; fprintf(g, "%s\"%g\": [%u, %llu]", k ? ", " : "", qs[k], v, (unsigned long long)deg(v)); }
    fprintf(g, "}}\n"); fclose(g);
}
