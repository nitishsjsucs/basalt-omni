// tests/models/minicpmo/model_ref_test.cpp - the whole MiniCPM-o language model on a tiny pack made here, through the
// adapter's start and its sessions, against the checkpoint's maths in double (needs a GPU; exits 77 without one).
//
// The reference is the Qwen3 decoder as the checkpoint defines it, on the values the pack's bytes stand for: per layer
// x += o(attention(norm(x))), then x += down(silu(gate(n)) * up(n)) with n = norm(x); in the attention q and k RMS-normed
// per head with their weights and rotated (pairs i and i + 64, base 1e6), v as projected, scores q . k / sqrt(128), causal;
// the final norm, then the head's own rows. Beside it stand the mistakes that still give plausible text (v normed, the
// scale missing or applied twice, another rotary layout or base, the MLP reading the rows from before the attention, no
// final norm, the embedding as the head, q and k not normed): the engine's logits must sit close to the reference and
// far from each of them. Then what must be bitwise: a row in any window, a prompt split in two reads, embedding rows that
// are the tokens' own, a batch window against each session alone, and cells saved from one session and restored to
// another. Run for an FP8 MLP and for NVFP4 planes.
#include "tiny_pack.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/adapter.hpp"
#include "models/minicpmo/adapter.hpp"
#include "models/minicpmo/session_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
using minicpmo_tiny::Geo;
using minicpmo_tiny::Values;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
[[noreturn]] void die(const char* what, const std::string& msg) {
    std::fprintf(stderr, "%s: %s\n", what, msg.c_str());
    std::exit(1);
}

// ---- the reference

struct Maths {
    const char* name = "the checkpoint's";
    bool v_normed = false;         // v RMS-normed per head
    double score_div = 0;          // 0: sqrt(head width)
    bool rope = true;
    bool rope_adjacent = false;    // pairs (2i, 2i + 1) in place of (i, i + 64)
    double rope_base = 0;          // 0: the pack's
    bool mlp_before_attn = false;  // the MLP reads the rows the attention read
    bool final_norm = true;
    bool tied_head = false;        // the embedding's rows as the head
    bool qk_normed = true;
};

// y = W x for W [rows][K]
void product(const std::vector<float>& W, int rows, int K, const double* x, double* y) {
    for (int r = 0; r < rows; ++r) {
        const float* w = W.data() + (size_t) r * K;
        double s = 0;
        for (int k = 0; k < K; ++k) s += (double) w[k] * x[k];
        y[r] = s;
    }
}
void rms_norm(const double* x, const float* w, int n, double eps, double* y) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0);
}

// The logits after each of the positions `at` of `tok` read from position 0.
std::vector<std::vector<double>> ref_logits(const Values& w, const std::vector<int32_t>& tok, const std::vector<int>& at, const Maths& m) {
    const Geo& g = w.g;
    const int T = *std::max_element(at.begin(), at.end()) + 1, E = g.n_embd, F = g.n_ff, hd = g.head_dim, qd = g.q_dim(), kd = g.kv_dim();
    const int G = g.n_head / g.n_kv;
    const double div = m.score_div > 0 ? m.score_div : std::sqrt((double) hd), base = m.rope_base > 0 ? m.rope_base : g.rope_base;
    std::vector<double> x((size_t) T * E);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < E; ++i) x[(size_t) t * E + i] = w.embd[(size_t) tok[(size_t) t] * E + i];
    const auto head_row = [&](double* v, const float* nw, int pos, bool norm, bool rotate) {
        std::vector<double> y(v, v + hd);
        if (norm) rms_norm(v, nw, hd, g.eps, y.data());
        std::vector<double> z = y;
        if (rotate && m.rope)
            for (int i = 0; i < hd / 2; ++i) {
                const double ang = pos * std::pow(base, -2.0 * i / hd), c = std::cos(ang), s = std::sin(ang);
                const int a = m.rope_adjacent ? 2 * i : i, b = m.rope_adjacent ? 2 * i + 1 : i + hd / 2;
                z[(size_t) a] = y[(size_t) a] * c - y[(size_t) b] * s;
                z[(size_t) b] = y[(size_t) b] * c + y[(size_t) a] * s;
            }
        std::copy(z.begin(), z.end(), v);
    };
    std::vector<double> n((size_t) E), q((size_t) T * qd), k((size_t) T * kd), v((size_t) T * kd), att((size_t) qd), tmp((size_t) std::max(E, F)),
        gt((size_t) F), up((size_t) F);
    for (const minicpmo_tiny::LayerValues& L : w.layers) {
        const std::vector<double> before = x;
        for (int t = 0; t < T; ++t) {
            rms_norm(x.data() + (size_t) t * E, L.attn_norm.data(), E, g.eps, n.data());
            product(L.q, qd, E, n.data(), q.data() + (size_t) t * qd);
            product(L.k, kd, E, n.data(), k.data() + (size_t) t * kd);
            product(L.v, kd, E, n.data(), v.data() + (size_t) t * kd);
            for (int h = 0; h < g.n_head; ++h) head_row(q.data() + (size_t) t * qd + (size_t) h * hd, L.q_norm.data(), t, m.qk_normed, true);
            for (int h = 0; h < g.n_kv; ++h) {
                head_row(k.data() + (size_t) t * kd + (size_t) h * hd, L.k_norm.data(), t, m.qk_normed, true);
                if (m.v_normed) head_row(v.data() + (size_t) t * kd + (size_t) h * hd, nullptr, t, true, false);
            }
        }
        for (int t = 0; t < T; ++t) {
            for (int hq = 0; hq < g.n_head; ++hq) {
                const int h = hq / G;
                const double* qq = q.data() + (size_t) t * qd + (size_t) hq * hd;
                std::vector<double> s((size_t) t + 1);
                double M = -1e300, sum = 0;
                for (int j = 0; j <= t; ++j) {
                    const double* kk = k.data() + (size_t) j * kd + (size_t) h * hd;
                    double d = 0;
                    for (int i = 0; i < hd; ++i) d += qq[i] * kk[i];
                    M = std::max(M, s[(size_t) j] = d / div);
                }
                for (double& e : s) sum += (e = std::exp(e - M));
                double* o = att.data() + (size_t) hq * hd;
                std::fill(o, o + hd, 0.0);
                for (int j = 0; j <= t; ++j) {
                    const double* vv = v.data() + (size_t) j * kd + (size_t) h * hd;
                    for (int i = 0; i < hd; ++i) o[i] += s[(size_t) j] / sum * vv[i];
                }
            }
            product(L.o, E, qd, att.data(), tmp.data());
            double* xr = x.data() + (size_t) t * E;
            for (int i = 0; i < E; ++i) xr[i] += tmp[(size_t) i];
        }
        for (int t = 0; t < T; ++t) {
            double* xr = x.data() + (size_t) t * E;
            rms_norm(m.mlp_before_attn ? before.data() + (size_t) t * E : xr, L.ffn_norm.data(), E, g.eps, n.data());
            product(L.gate, F, E, n.data(), gt.data());
            product(L.up, F, E, n.data(), up.data());
            for (int i = 0; i < F; ++i) gt[(size_t) i] = gt[(size_t) i] / (1.0 + std::exp(-gt[(size_t) i])) * up[(size_t) i];
            product(L.down, E, F, gt.data(), tmp.data());
            for (int i = 0; i < E; ++i) xr[i] += tmp[(size_t) i];
        }
    }
    std::vector<std::vector<double>> out;
    for (const int t : at) {
        const double* xr = x.data() + (size_t) t * E;
        if (m.final_norm) rms_norm(xr, w.out_norm.data(), E, g.eps, n.data());
        else std::copy(xr, xr + E, n.begin());
        std::vector<double> logits((size_t) g.n_vocab);
        product(m.tied_head ? w.embd : w.head, g.n_vocab, E, n.data(), logits.data());
        out.push_back(std::move(logits));
    }
    return out;
}

double distance(const float* got, const std::vector<double>& want) {
    double d = 0;
    for (size_t i = 0; i < want.size(); ++i) d += (got[i] - want[i]) * (got[i] - want[i]);
    return std::sqrt(d);
}
double norm_of(const std::vector<double>& v) {
    double d = 0;
    for (const double x : v) d += x * x;
    return std::sqrt(d);
}

std::vector<Maths> mistakes() {
    std::vector<Maths> v(9);
    v[0].name = "v normed", v[0].v_normed = true;
    v[1].name = "no attention scale", v[1].score_div = 1.0;
    v[2].name = "the scale twice", v[2].score_div = 128.0;
    v[3].name = "no rotation", v[3].rope = false;
    v[4].name = "adjacent rotary pairs", v[4].rope_adjacent = true;
    v[5].name = "rotary base 1e4", v[5].rope_base = 1e4;
    v[6].name = "the MLP on the rows before the attention", v[6].mlp_before_attn = true;
    v[7].name = "no final norm", v[7].final_norm = false;
    v[8].name = "the embedding as the head", v[8].tied_head = true;
    Maths raw;
    raw.name = "q and k not normed", raw.qk_normed = false;
    v.push_back(raw);
    return v;
}

// `got` (the engine's logits after position `pos`) against the reference and the mistakes: within `tol` of the
// reference's norm, and no further from it than `ratio` of the distance to any mistake.
void judge(const char* path, const Values& w, const std::vector<int32_t>& tok, int pos, const float* got, double tol, double ratio) {
    const std::vector<double> want = ref_logits(w, tok, {pos}, Maths{})[0];
    const double d = distance(got, want), rel = d / norm_of(want);
    char line[200];
    std::snprintf(line, sizeof line, "%s, position %d: the logits are the reference's (relative error %.4f, bound %.2f)", path, pos, rel, tol);
    check(rel < tol, line);
    for (const Maths& m : mistakes()) {
        const double dm = distance(got, ref_logits(w, tok, {pos}, m)[0]);
        std::snprintf(line, sizeof line, "  and not those of '%s' (%.4f of that distance, bound %.2f)", m.name, d / dm, ratio);
        check(d < ratio * dm, line);
    }
}

// ---- the engine

// The logits after each of `n` tokens at pos.., read in decode windows of the given sizes (16 rows at most each).
std::vector<float> decode(model::ModelSession& s, const int32_t* tok, int n, int64_t pos, const std::vector<int>& windows, int V) {
    std::vector<float> out((size_t) n * V);
    int32_t picks[16];
    int t0 = 0;
    for (size_t i = 0; t0 < n; ++i) {
        const int rows = std::min(windows[std::min(i, windows.size() - 1)], n - t0);
        model::DecodeRequest r;
        r.tokens = tok + t0;
        r.n_tokens = rows;
        r.pos = pos + t0;
        r.row_tokens = picks;
        if (const model::Result e = s.decode_window(r); !e.ok()) die("decode", e.message);
        for (int k = 0; k < rows; ++k)
            if (const model::Result e = s.copy_logits(k, out.data() + (size_t) (t0 + k) * V); !e.ok()) die("copy_logits", e.message);
        t0 += rows;
    }
    return out;
}

// One token at `pos`: its logits, and the greedy pick.
std::vector<float> step(model::ModelSession& s, int32_t tok, int64_t pos, int V, int32_t* next = nullptr) {
    std::vector<float> out((size_t) V);
    int32_t pick = -1;
    model::DecodeRequest r;
    r.tokens = &tok;
    r.n_tokens = 1;
    r.pos = pos;
    r.logits = out.data();
    r.next_token = &pick;
    if (const model::Result e = s.decode_window(r); !e.ok()) die("decode", e.message);
    if (next) *next = pick;
    return out;
}

void read(model::ModelSession& s, const int32_t* tok, int n, int64_t pos) {
    model::PrefillRequest p;
    p.tokens = tok;
    p.n_tokens = n;
    p.pos = pos;
    p.total_tokens = n;
    if (const model::Result e = s.prefill_chunk(p); !e.ok()) die("prefill", e.message);
}

bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

void run(bool nvfp4) {
    const std::string tag = nvfp4 ? "NVFP4 MLP" : "FP8 MLP";
    Geo g;
    g.mlp_nvfp4 = nvfp4;
    Values w;
    const minicpmo_tiny::Pack pack = minicpmo_tiny::make_pack(g, nvfp4 ? 3 : 2, &w);
    const minicpmo_tiny::TempFile file(nvfp4 ? "minicpmo_model_ref_nvfp4.basalt" : "minicpmo_model_ref_fp8.basalt");
    if (!pack.write(file.path)) die("pack", "cannot write " + file.path);
    const std::unique_ptr<model::ModelAdapter> a = models::minicpmo::make_adapter();
    model::LoadRequest req;
    req.paths = {file.path};
    req.max_context = 2048;
    req.sessions = 2;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) die("start", e.message);
    check(started.model->desc().n_layers == g.n_layers && started.model->desc().n_vocab == g.n_vocab && started.model->context() == 2048,
          tag + ": the start describes the pack");
    model::ModelSession& s0 = *started.sessions[0];
    const int V = g.n_vocab, E = g.n_embd, N = 120;
    std::vector<int32_t> tok(140);
    uint32_t x = nvfp4 ? 777u : 12345u;
    for (int32_t& t : tok) {
        x = x * 1664525u + 1013904223u;
        t = (int32_t) ((x >> 8) % (uint32_t) V);
    }

    // decode windows: every position's logits, in windows of several sizes
    const std::vector<float> dec = decode(s0, tok.data(), 40, 0, {1, 2, 5, 16, 16}, V);
    {
        const std::vector<int> at{0, 1, 7, 8, 23, 24, 39};
        const std::vector<std::vector<double>> want = ref_logits(w, tok, at, Maths{});
        double worst = 0;
        for (size_t i = 0; i < at.size(); ++i) worst = std::max(worst, distance(dec.data() + (size_t) at[i] * V, want[i]) / norm_of(want[i]));
        char line[160];
        std::snprintf(line, sizeof line, "%s: decode windows give the reference's logits at every position checked (worst relative error %.4f)",
                      tag.c_str(), worst);
        check(worst < 0.03, line);
    }
    judge((tag + ": decode windows").c_str(), w, tok, 39, dec.data() + (size_t) 39 * V, 0.03, 0.25);
    check(same(decode(s0, tok.data(), 40, 0, {16, 16, 8}, V), dec), tag + ": a row's logits are the same bits in any window");
    {   // the draw: greedy is the largest logit, a bias moves it
        int32_t next = -1;
        const std::vector<float> l = step(s0, tok[40], 40, V, &next);
        const int32_t arg = (int32_t) (std::max_element(l.begin(), l.end()) - l.begin());
        check(next == arg, tag + ": the greedy pick is the largest logit");
        std::vector<float> bias((size_t) V, 0.f);
        const int32_t other = (arg + 1) % V;
        bias[(size_t) other] = 1e6f;
        if (const model::Result e = s0.set_logit_bias(bias.data()); !e.ok()) die("set_logit_bias", e.message);
        step(s0, tok[40], 40, V, &next);
        check(next == other, tag + ": a logit bias moves the pick");
        if (const model::Result e = s0.set_logit_bias(nullptr); !e.ok()) die("set_logit_bias", e.message);
    }

    // the prompt path: N tokens as one chunk, then the next token through a decode window
    read(s0, tok.data(), N, 0);
    const std::vector<float> after = step(s0, tok[(size_t) N], N, V);
    judge((tag + ": a prompt chunk, then a window").c_str(), w, tok, N, after.data(), nvfp4 ? 0.30 : 0.15, 0.7);

    if (started.sessions.size() < 2) {
        check(false, tag + ": the start made two sessions (the checks of a second session did not run)");
        return;
    }
    model::ModelSession& s1 = *started.sessions[1];
    read(s1, tok.data(), 70, 0);
    read(s1, tok.data() + 70, N - 70, 70);
    check(same(step(s1, tok[(size_t) N], N, V), after), tag + ": a prompt read in two calls leaves the same bits as one");
    {   // embedding rows from outside: the tokens' own rows give the tokens' result
        std::vector<float> rows((size_t) N * E);
        for (int t = 0; t < N; ++t) std::copy_n(w.embd.data() + (size_t) tok[(size_t) t] * E, E, rows.data() + (size_t) t * E);
        if (const model::Result e = s1.prefill_embeddings(rows.data(), N, 0, {}); !e.ok()) die("prefill_embeddings", e.message);
        check(same(step(s1, tok[(size_t) N], N, V), after), tag + ": embedding rows that are the tokens' own leave the same bits");
    }
    {   // a batch window of the two sessions against each alone
        const int32_t ta = tok[(size_t) N + 1], tb = tok[(size_t) N + 2];
        const std::vector<float> la = step(s0, ta, N + 1, V), lb = step(s1, tb, N + 1, V);
        std::vector<float> ba((size_t) V), bb((size_t) V);
        model::DecodeRequest reqs[2];
        reqs[0].tokens = &ta, reqs[0].n_tokens = 1, reqs[0].pos = N + 1, reqs[0].logits = ba.data();
        reqs[1].tokens = &tb, reqs[1].n_tokens = 1, reqs[1].pos = N + 1, reqs[1].logits = bb.data();
        model::ModelSession* peers[2] = {&s0, &s1};
        if (const model::Result e = s0.decode_batch(peers, reqs, 2); !e.ok()) die("decode_batch", e.message);
        check(same(ba, la) && same(bb, lb), tag + ": a batch window gives each session the bits it gets alone");
    }
    {   // the first session's cells in the second: the same conversation
        std::vector<core::ConversationKv> kv;
        if (const model::Result e = s0.save_cells(kv, N + 2); !e.ok()) die("save_cells", e.message);
        check(kv.size() == (size_t) g.n_layers && s0.cells_bytes(N + 2) == (size_t) g.n_layers * 2 * (N + 2) * (size_t) g.kv_dim() * 2,
              tag + ": the saved cells are every layer's K and V");
        s1.kv_trim(0);
        if (const model::Result e = s1.restore_cells(kv, N + 2); !e.ok()) die("restore_cells", e.message);
        check(same(step(s1, tok[(size_t) N + 3], N + 2, V), step(s0, tok[(size_t) N + 3], N + 2, V)), tag + ": cells restored to another session continue with the same bits");
    }
    {   // embedding rows through a decode window (the duplex unit's audio rows): the tokens' own rows give the tokens' bits
        auto* rows_session = dynamic_cast<models::minicpmo::Session*>(&s1);
        check(rows_session != nullptr, tag + ": the session is the model's own");
        if (rows_session) {
            const int n = 5;   // tokens N + 4 .. N + 8 at positions N + 3 ..
            std::vector<float> rows((size_t) n * E), got((size_t) V), want;
            for (int t = 0; t < n; ++t) std::copy_n(w.embd.data() + (size_t) tok[(size_t) (N + 4 + t)] * E, E, rows.data() + (size_t) t * E);
            for (int t = 0; t < n; ++t) want = step(s0, tok[(size_t) (N + 4 + t)], N + 3 + t, V);
            if (const model::Result e = rows_session->decode_rows(rows.data(), n, N + 3, got.data()); !e.ok()) die("decode_rows", e.message);
            check(same(got, want), tag + ": embedding rows read as a decode window give the tokens' logits, the same bits");
            check(same(step(s1, tok[(size_t) N + 9], N + 8, V), step(s0, tok[(size_t) N + 9], N + 8, V)),
                  tag + ": and the conversation goes on from them with the same bits");
        }
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    run(false);
    run(true);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
