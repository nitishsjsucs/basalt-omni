// src/models/minicpmo/kernels/kernels_parity.cpp - the MiniCPM-o attention kernels (head width 128) against a CPU reference
// in double of the Qwen3 layer's attention as the checkpoint defines it: q and k RMS-normed per head with their weights,
// rotated at the position (every pair, dims i and i + 64, base 1e6), v as projected, scores q . k / sqrt(128), softmax,
// causal. The kernels take the q weights with the scale folded in (fold_attn_scale); the reference divides the scores.
// Checks: the preparation (the queries, the cache cells: the values bitwise the projections' fp16), the decode attention
// (short and chunked key runs), its bf16 output, a batch window of two conversations bitwise equal to each alone, the
// prompt attention against the same reference and split anywhere bitwise equal to one call, a dropped range of positions
// against the same cells written at their new positions; then microbench lines.
#include "basalt/models/minicpmo/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::minicpmo;

namespace {

constexpr int HD = kHeadDim;
constexpr double kBase = 1e6;
constexpr double kEps = 1e-6;

int failures = 0;

void expect(bool ok, const char* what, double err) {
    std::printf("%-74s %s (max err %.3g)\n", what, ok ? "ok" : "FAIL", err);
    if (!ok) ++failures;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T>
T* room(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    return p;
}

std::vector<float> randv(size_t n, std::mt19937& rng, float scale = 1.f) {
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

double h2d(double x) { return (double) __half2float(__float2half_rn((float) x)); }

// One layer's weights and projections: positions 0..P-1 of one conversation.
struct Layer {
    LayerShape sh;
    int P = 0;
    std::vector<float> qn, kn;        // the checkpoint's q and k norm weights
    std::vector<float> q, k, v;       // every position's projection outputs
    int qd() const { return sh.n_head * HD; }
    int kd() const { return sh.n_kv * HD; }
};

Layer make_layer(const LayerShape& sh, int P, std::mt19937& rng) {
    Layer L;
    L.sh = sh, L.P = P;
    L.qn = randv(HD, rng, 0.3f), L.kn = randv(HD, rng, 0.3f);
    for (float& x : L.qn) x += 1.f;
    for (float& x : L.kn) x += 1.f;
    L.q = randv((size_t) P * L.qd(), rng, 2.f), L.k = randv((size_t) P * L.kd(), rng, 2.f), L.v = randv((size_t) P * L.kd(), rng, 1.5f);
    return L;
}

// The reference's head row: x * rsqrt(mean(x^2) + eps) * w, then rotate_half at `pos`.
std::vector<double> normed_rotated(const float* x, const float* w, int pos) {
    double ss = 0;
    for (int i = 0; i < HD; ++i) ss += (double) x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / HD + kEps);
    std::vector<double> y(HD), z(HD);
    for (int i = 0; i < HD; ++i) y[i] = x[i] * inv * w[i];
    for (int i = 0; i < HD / 2; ++i) {
        const double ang = pos * std::pow(kBase, -2.0 * i / HD);
        const double c = std::cos(ang), s = std::sin(ang);
        z[i] = y[i] * c - y[i + HD / 2] * s;
        z[i + HD / 2] = y[i + HD / 2] * c + y[i] * s;
    }
    return z;
}

// The reference's caches (keys normed and rotated, values as projected, both as the fp16 cache holds them) and the
// attention of position p's query head hq over keys 0..p.
struct Ref {
    const Layer& L;
    std::vector<std::vector<double>> K, V;   // [position * n_kv + head]
    explicit Ref(const Layer& l) : L(l), K((size_t) l.P * l.sh.n_kv), V((size_t) l.P * l.sh.n_kv) {
        for (int p = 0; p < L.P; ++p)
            for (int h = 0; h < L.sh.n_kv; ++h) {
                const size_t at = (size_t) p * L.kd() + (size_t) h * HD;
                std::vector<double> kk = normed_rotated(L.k.data() + at, L.kn.data(), p), vv(HD);
                for (double& x : kk) x = h2d(x);
                for (int i = 0; i < HD; ++i) vv[i] = h2d(L.v[at + i]);
                K[(size_t) p * L.sh.n_kv + h] = std::move(kk);
                V[(size_t) p * L.sh.n_kv + h] = std::move(vv);
            }
    }
    std::vector<double> attend(int p, int hq) const {
        const int h = hq / (L.sh.n_head / L.sh.n_kv);
        const std::vector<double> qq = normed_rotated(L.q.data() + (size_t) p * L.qd() + (size_t) hq * HD, L.qn.data(), p);
        std::vector<double> s((size_t) p + 1);
        double M = -1e300;
        for (int j = 0; j <= p; ++j) {
            double d = 0;
            for (int i = 0; i < HD; ++i) d += qq[i] * K[(size_t) j * L.sh.n_kv + h][i];
            s[(size_t) j] = d / std::sqrt((double) HD);
            M = std::max(M, s[(size_t) j]);
        }
        double sum = 0;
        for (double& x : s) sum += (x = std::exp(x - M));
        std::vector<double> o(HD, 0.0);
        for (int j = 0; j <= p; ++j)
            for (int i = 0; i < HD; ++i) o[i] += s[(size_t) j] * V[(size_t) j * L.sh.n_kv + h][i];
        for (double& x : o) x /= sum;
        return o;
    }
};

// The layer on the card: its weights (the scale folded into the q weights, as the loader does), rotary tables,
// projections, and caches of `cap` cells.
struct Card {
    float *q = nullptr, *k = nullptr, *v = nullptr, *qn = nullptr, *kn = nullptr;
    RopeTab rope;
    void *ck = nullptr, *cv = nullptr;
    Card(const Layer& L, int64_t cap) {
        std::vector<float> folded = L.qn;
        fold_attn_scale(folded.data());
        std::vector<float> lo(rope_lo_floats()), hi(rope_hi_floats(cap));
        rope_tables(kBase, cap, lo.data(), hi.data());
        q = dev(L.q), k = dev(L.k), v = dev(L.v), qn = dev(folded), kn = dev(L.kn);
        rope = {dev(lo), dev(hi)};
        cudaMalloc(&ck, (size_t) cap * L.kd() * 2);
        cudaMalloc(&cv, (size_t) cap * L.kd() * 2);
    }
    ~Card() {
        for (void* p : {(void*) q, (void*) k, (void*) v, (void*) qn, (void*) kn, (void*) rope.lo, (void*) rope.hi, ck, cv}) cudaFree(p);
    }
    Prep prep(const Layer& L, int p0, const int32_t* dpos, float* q_out) const {
        Prep pr;
        pr.q = q + (size_t) p0 * L.qd(), pr.k = k + (size_t) p0 * L.kd(), pr.v = v + (size_t) p0 * L.kd();
        pr.ldq = L.qd(), pr.ldk = L.kd(), pr.ldv = L.kd(), pr.pos = dpos, pr.q_norm = qn, pr.k_norm = kn, pr.rope = rope;
        pr.eps = (float) kEps, pr.sh = L.sh, pr.q_out = q_out;
        pr.kv.c[0] = {ck, cv, 0};
        return pr;
    }
};

// P positions written through attn_prep in windows of R rows; the last window's decode attention, its bf16 form, the
// prepared queries and the cache cells against the reference.
void decode_case(const char* name, const LayerShape& sh, int P, int R, std::mt19937& rng) {
    const Layer L = make_layer(sh, P, rng);
    const Card c(L, P);
    const int qd = L.qd(), kd = L.kd();
    float *qp = room<float>((size_t) R * qd), *out = room<float>((size_t) R * qd), *scr = room<float>(attn_scratch_floats(R, sh.n_head));
    uint16_t* act = room<uint16_t>((size_t) R * qd);
    int32_t* dpos = room<int32_t>((size_t) R);
    std::vector<int32_t> pos((size_t) R);
    int n = 0, p0 = 0;
    for (; p0 < P; p0 += R) {
        n = std::min(R, P - p0);
        for (int i = 0; i < n; ++i) pos[(size_t) i] = p0 + i;
        cudaMemcpy(dpos, pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
        const Prep pr = c.prep(L, p0, dpos, qp);
        attn_prep(pr, n, nullptr);
        Attn a;
        a.q = qp, a.pos = dpos, a.sh = sh, a.kv = pr.kv, a.scratch = scr, a.out = out;
        attn_decode(a, n, nullptr);
        if (p0 + R >= P) {   // the last window again, as the next product's bf16 rows
            a.out = nullptr, a.act = act;
            attn_decode(a, n, nullptr);
        }
    }
    cudaDeviceSynchronize();
    const int last0 = (P - 1) / R * R;
    const std::vector<float> got = host(out, (size_t) n * qd), gq = host(qp, (size_t) n * qd);
    const std::vector<uint16_t> ga = host(act, (size_t) n * qd);
    const std::vector<__half> gk = host((const __half*) c.ck, (size_t) P * kd), gv = host((const __half*) c.cv, (size_t) P * kd);
    const Ref ref(L);
    double eq = 0, ek = 0, eo = 0;
    bool v_raw = true, bf16 = true;
    std::vector<float> folded = L.qn;
    fold_attn_scale(folded.data());
    for (int t = 0; t < n; ++t)
        for (int hq = 0; hq < sh.n_head; ++hq) {
            const int p = last0 + t;
            const std::vector<double> qq = normed_rotated(L.q.data() + (size_t) p * qd + (size_t) hq * HD, folded.data(), p);
            const std::vector<double> o = ref.attend(p, hq);
            for (int i = 0; i < HD; ++i) {
                const size_t at = ((size_t) t * sh.n_head + hq) * HD + i;
                eq = std::max(eq, std::fabs(qq[(size_t) i] - gq[at]));
                eo = std::max(eo, std::fabs(o[(size_t) i] - got[at]));
                bf16 = bf16 && ga[at] == basalt::kernels::bf16_from_f32(got[at]);
            }
        }
    for (size_t i = 0; i < gk.size(); ++i) {   // a key within one fp16 step of the reference's, a value the very bits
        const double want_k = ref.K[i / HD][i % HD];
        ek = std::max(ek, std::fabs(want_k - (double) __half2float(gk[i])) / std::max(std::fabs(want_k), 1e-3));
        const __half want_v = __float2half_rn(L.v[i]);
        v_raw = v_raw && std::memcmp(&gv[i], &want_v, 2) == 0;
    }
    char line[160];
    std::snprintf(line, sizeof line, "%s: decode attention", name);
    expect(eo < 2e-2, line, eo);   // keys and probabilities rounded to fp16, values of scale 1.5
    expect(eq < 1e-5, "  the prepared queries (normed, scaled, rotated)", eq);
    expect(ek < 1.5e-3, "  the cached keys (normed, rotated, fp16; relative)", ek);
    expect(v_raw, "  the cached values: bitwise the projections' fp16 (not normed)", 0.0);
    expect(bf16, "  the bf16 output: bitwise the fp32 output rounded", 0.0);
    for (void* p : {(void*) qp, (void*) out, (void*) scr, (void*) act, (void*) dpos}) cudaFree(p);
}

// Two conversations of one layer in one call against each alone: the queries, the cells written and the attention, bitwise.
void batch_check(const char* name, const LayerShape& sh, std::mt19937& rng) {
    const int P[2] = {300, 77}, R[2] = {2, 3}, cap = 1024, rows = R[0] + R[1];
    const Layer L = make_layer(sh, rows, rng);   // the rows' projections: conversation 0's two rows, then conversation 1's three
    const int qd = L.qd(), kd = L.kd();
    const Card c(L, cap);
    void* cell[2][2];
    std::vector<__half> fill[2][2];
    for (int s = 0; s < 2; ++s)
        for (int j = 0; j < 2; ++j) {
            cudaMalloc(&cell[s][j], (size_t) cap * kd * 2);
            const std::vector<float> f = randv((size_t) cap * kd, rng);
            fill[s][j].resize(f.size());
            for (size_t i = 0; i < f.size(); ++i) fill[s][j][i] = __float2half_rn(f[i]);
        }
    const auto reset = [&] {
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < 2; ++j) cudaMemcpy(cell[s][j], fill[s][j].data(), fill[s][j].size() * 2, cudaMemcpyHostToDevice);
    };
    float *qp = room<float>((size_t) rows * qd), *out = room<float>((size_t) rows * qd), *scr = room<float>(attn_scratch_floats(rows, sh.n_head));
    int32_t* dpos = room<int32_t>((size_t) rows);
    struct Got {
        std::vector<float> q, out;
        std::vector<__half> cells;
    };
    const auto run = [&](int row0, int n, const std::vector<int32_t>& pos, const KvSegs& kv) {
        cudaMemcpy(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        Prep pr = c.prep(L, row0, dpos, qp);
        pr.kv = kv;
        attn_prep(pr, n, nullptr);
        Attn a;
        a.q = qp, a.pos = dpos, a.sh = sh, a.kv = kv, a.scratch = scr, a.out = out;
        attn_decode(a, n, nullptr);
        cudaDeviceSynchronize();
        return Got{host(qp, (size_t) n * qd), host(out, (size_t) n * qd), {}};
    };
    const auto cells = [&] {   // the cells the rows wrote, conversation by conversation, keys then values
        std::vector<__half> all;
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < 2; ++j) {
                const std::vector<__half> part = host((const __half*) cell[s][j] + (size_t) P[s] * kd, (size_t) R[s] * kd);
                all.insert(all.end(), part.begin(), part.end());
            }
        return all;
    };
    reset();
    Got solo;
    for (int s = 0; s < 2; ++s) {
        KvSegs kv;
        kv.c[0] = {cell[s][0], cell[s][1], 0};
        std::vector<int32_t> pos;
        for (int i = 0; i < R[s]; ++i) pos.push_back(P[s] + i);
        const Got g = run(s == 0 ? 0 : R[0], R[s], pos, kv);
        solo.q.insert(solo.q.end(), g.q.begin(), g.q.end());
        solo.out.insert(solo.out.end(), g.out.begin(), g.out.end());
    }
    solo.cells = cells();
    reset();
    KvSegs kv;
    kv.at.n = 2;
    kv.at.row0[0] = 0, kv.at.row0[1] = R[0], kv.at.row0[2] = rows;
    for (int s = 0; s < 2; ++s) kv.c[s] = {cell[s][0], cell[s][1], 0};
    std::vector<int32_t> pos;
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < R[s]; ++i) pos.push_back(P[s] + i);
    Got both = run(0, rows, pos, kv);
    both.cells = cells();
    const bool same = std::memcmp(both.out.data(), solo.out.data(), both.out.size() * 4) == 0 &&
                      std::memcmp(both.q.data(), solo.q.data(), both.q.size() * 4) == 0 &&
                      std::memcmp(both.cells.data(), solo.cells.data(), both.cells.size() * 2) == 0;
    expect(same, name, 0.0);
    for (int s = 0; s < 2; ++s)
        for (int j = 0; j < 2; ++j) cudaFree(cell[s][j]);
    for (void* p : {(void*) qp, (void*) out, (void*) scr, (void*) dpos}) cudaFree(p);
}

// The prompt attention of the last C of P positions (every position's keys written first, the earlier ones in decode
// windows) against the reference, and the rows split in two calls at each of `cuts` bitwise equal to one call.
void prompt_case(const char* name, const LayerShape& sh, int past, int C, std::mt19937& rng) {
    const int P = past + C;
    const Layer L = make_layer(sh, P, rng);
    const Card c(L, P);
    const int qd = L.qd();
    float *qp = room<float>((size_t) C * qd), *one = room<float>((size_t) C * qd), *two = room<float>((size_t) C * qd);
    std::vector<int32_t> pos((size_t) P);
    for (int i = 0; i < P; ++i) pos[(size_t) i] = i;
    int32_t* dpos = dev(pos);
    for (int p0 = 0; p0 < past; p0 += kRows) attn_prep(c.prep(L, p0, dpos + p0, qp), std::min<int>(kRows, past - p0), nullptr);
    attn_prep(c.prep(L, past, dpos + past, qp), C, nullptr);
    AttnPrompt ap;
    ap.q = qp, ap.pos0 = past, ap.sh = sh, ap.kv = {c.ck, c.cv, 0}, ap.out = one;
    attn_prompt(ap, C, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> o = host(one, (size_t) C * qd);
    const Ref ref(L);
    double err = 0;
    const int step = std::max(1, C / 24);   // the reference over a spread of the rows, the first and the last among them
    for (int t = 0; t < C; t = t + step < C || t == C - 1 ? t + step : C - 1)
        for (int hq = 0; hq < sh.n_head; ++hq) {
            const std::vector<double> want = ref.attend(past + t, hq);
            for (int i = 0; i < HD; ++i) err = std::max(err, std::fabs(want[(size_t) i] - o[((size_t) t * sh.n_head + hq) * HD + i]));
        }
    char line[160];
    std::snprintf(line, sizeof line, "%s: prompt attention", name);
    expect(err < 2e-2, line, err);   // queries, keys and probabilities rounded to fp16
    bool same = true;
    for (const int c1 : {1, C / 3 + 5, C / 2, C - 1}) {   // rows [0, c1) and [c1, C)
        if (c1 <= 0 || c1 >= C) continue;
        AttnPrompt a1 = ap, a2 = ap;
        a1.out = two;
        a2.q = qp + (size_t) c1 * qd, a2.pos0 = past + c1, a2.out = two + (size_t) c1 * qd;
        attn_prompt(a1, c1, nullptr);
        attn_prompt(a2, C - c1, nullptr);
        cudaDeviceSynchronize();
        const std::vector<float> split = host(two, (size_t) C * qd);
        same = same && std::memcmp(split.data(), o.data(), o.size() * 4) == 0;
    }
    expect(same, "  split in two calls anywhere: bitwise the same", 0.0);
    for (void* p : {(void*) qp, (void*) one, (void*) two, (void*) dpos}) cudaFree(p);
}

// Positions [first, first + count) dropped from a conversation of P: the cells after them must be what attn_prep writes
// for the same projections at their new positions. The values are the very bits; a key was rounded to fp16, turned and
// rounded again, so it sits within two fp16 steps of the key written afresh.
void rebase_case(const char* name, const LayerShape& sh, int P, int first, int count, std::mt19937& rng) {
    const Layer L = make_layer(sh, P, rng);
    const int kd = L.kd(), qd = L.qd(), moved = P - first - count;
    const Card c(L, P), fresh(L, P);
    float* qp = room<float>((size_t) kRows * qd);
    std::vector<int32_t> pos((size_t) P), newpos((size_t) P);
    for (int i = 0; i < P; ++i) pos[(size_t) i] = i, newpos[(size_t) i] = i < first + count ? i : i - count;
    int32_t *dpos = dev(pos), *dnew = dev(newpos);
    for (int p0 = 0; p0 < P; p0 += kRows) attn_prep(c.prep(L, p0, dpos + p0, qp), std::min<int>(kRows, P - p0), nullptr);
    // the reference: the kept positions' projections written at the positions they move to (the dropped rows first, so the
    // moved ones overwrite the cells they share)
    for (int p0 = 0; p0 < P; p0 += kRows) attn_prep(fresh.prep(L, p0, dnew + p0, qp), std::min<int>(kRows, P - p0), nullptr);
    kv_rebase({c.ck, c.cv, 0}, sh, c.rope, first, count, moved, nullptr);
    cudaDeviceSynchronize();
    const size_t n = (size_t) (first + moved) * kd;
    const std::vector<__half> gk = host((const __half*) c.ck, n), gv = host((const __half*) c.cv, n);
    const std::vector<__half> wk = host((const __half*) fresh.ck, n), wv = host((const __half*) fresh.cv, n);
    double ek = 0;
    bool v_same = true, prefix_same = true;
    for (size_t i = 0; i < n; ++i) {
        const double a = __half2float(gk[i]), b = __half2float(wk[i]);
        if (i < (size_t) first * kd) prefix_same = prefix_same && std::memcmp(&gk[i], &wk[i], 2) == 0;
        else ek = std::max(ek, std::fabs(a - b) / std::max(std::fabs(b), 1e-2));
        v_same = v_same && std::memcmp(&gv[i], &wv[i], 2) == 0;
    }
    char line[200];
    std::snprintf(line, sizeof line, "%s: a dropped range's keys are those written at the new positions (relative)", name);
    expect(ek < 4e-3, line, ek);
    expect(v_same, "  the moved values: the very bits", 0.0);
    expect(prefix_same, "  the cells before the range: untouched", 0.0);
    for (void* p : {(void*) qp, (void*) dpos, (void*) dnew}) cudaFree(p);
}

// Microbench lines: the decode attention of one row over P keys, the prompt attention of C rows after `past` positions
// (cache contents random).
void bench(const LayerShape& sh, std::mt19937& rng) {
    const int qd = sh.n_head * HD, kd = sh.n_kv * HD;
    const auto cache = [&](int64_t cap, void*& ck, void*& cv) {
        std::vector<__half> cells((size_t) cap * kd);
        std::normal_distribution<float> d(0.f, 0.3f);
        for (__half& x : cells) x = __float2half_rn(d(rng));
        ck = dev(cells), cv = dev(cells);
    };
    for (const int P : {512, 4096, 32768}) {
        void *ck = nullptr, *cv = nullptr;
        cache(P, ck, cv);
        float *dq = dev(randv((size_t) qd, rng, 0.3f)), *out = room<float>((size_t) qd), *scr = room<float>(attn_scratch_floats(1, sh.n_head));
        int32_t* dpos = dev(std::vector<int32_t>{P - 1});
        Attn a;
        a.q = dq, a.pos = dpos, a.sh = sh, a.scratch = scr, a.out = out;
        a.kv.c[0] = {ck, cv, 0};
        for (int i = 0; i < 20; ++i) attn_decode(a, 1, nullptr);
        cudaDeviceSynchronize();
        const int iters = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) attn_decode(a, 1, nullptr);
        cudaDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("bench attn_decode (%dx128, %d kv) %d keys, 1 row: %.1f us, %.0f GB/s\n", sh.n_head, sh.n_kv, P, us,
                    (double) P * kd * 2 * 2 / us / 1e3);
        for (void* p : {ck, cv, (void*) dq, (void*) out, (void*) scr, (void*) dpos}) cudaFree(p);
    }
    {
        const int past = 8192, C = 2048;
        void *ck = nullptr, *cv = nullptr;
        cache(past + C, ck, cv);
        float *dq = dev(randv((size_t) C * qd, rng, 0.3f)), *out = room<float>((size_t) C * qd);
        AttnPrompt ap;
        ap.q = dq, ap.pos0 = past, ap.sh = sh, ap.kv = {ck, cv, 0}, ap.out = out;
        for (int i = 0; i < 3; ++i) attn_prompt(ap, C, nullptr);
        cudaDeviceSynchronize();
        const int iters = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) attn_prompt(ap, C, nullptr);
        cudaDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        double keys = 0;
        for (int r = 0; r < C; ++r) keys += past + r + 1;
        std::printf("bench attn_prompt (%dx128, %d kv) %d rows after %d: %.0f us, %.0f TFLOPS (fp16)\n", sh.n_head, sh.n_kv, C, past, us,
                    keys * sh.n_head * HD * 4 / us / 1e6);
        for (void* p : {ck, cv, (void*) dq, (void*) out}) cudaFree(p);
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(7);
    const LayerShape model{32, 8};   // the model's: 32 query heads, 4 to a key head
    decode_case("32x128, 8 kv, 203 positions, 5 rows", model, 203, 5, rng);
    decode_case("32x128, 8 kv, 1 position, 1 row", model, 1, 1, rng);
    decode_case("32x128, 8 kv, 150 positions, 1 row", model, 150, 1, rng);
    decode_case("32x128, 8 kv, chunked keys (2,500 positions), 16 rows", model, 2500, 16, rng);
    decode_case("32x128, 8 kv, chunked keys (9,000 positions), 3 rows", model, 9000, 3, rng);
    decode_case("4x128, 1 kv (group 4), 700 positions, 4 rows", {4, 1}, 700, 4, rng);
    decode_case("16x128, 16 kv (group 1), 333 positions, 6 rows", {16, 16}, 333, 6, rng);
    decode_case("32x128, 2 kv (group 16), 1,100 positions, 2 rows", {32, 2}, 1100, 2, rng);
    batch_check("batch of two conversations = each alone (32x128, 8 kv)", model, rng);
    batch_check("batch of two conversations = each alone (32x128, 2 kv: group 16)", {32, 2}, rng);
    prompt_case("32x128, 8 kv, 200 rows after 333", model, 333, 200, rng);
    prompt_case("32x128, 8 kv, 129 rows first", model, 0, 129, rng);
    prompt_case("32x128, 8 kv, 17 rows after 2,047", model, 2047, 17, rng);
    prompt_case("4x128, 1 kv (group 4), 300 rows after 1,500", {4, 1}, 1500, 300, rng);
    prompt_case("16x128, 16 kv (group 1), 77 rows after 40", {16, 16}, 40, 77, rng);
    prompt_case("32x128, 2 kv (group 16), 150 rows after 900", {32, 2}, 900, 150, rng);
    rebase_case("32x128, 8 kv, 700 positions, 150 dropped after 40", model, 700, 40, 150, rng);
    rebase_case("32x128, 8 kv, 3,000 positions, 37 dropped after 5 (many launches)", model, 3000, 5, 37, rng);
    rebase_case("4x128, 1 kv, 500 positions, the first 300 dropped", {4, 1}, 500, 0, 300, rng);
    bench(model, rng);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
