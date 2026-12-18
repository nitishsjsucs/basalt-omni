// src/models/minicpmo/vision/reference.cpp - see reference.hpp.
#include "models/minicpmo/vision/reference.hpp"

#include "cpu_pool.hpp"
#include "gemm_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace basalt::models::minicpmo {
namespace {

constexpr float kLnEps = 1e-6f;

// y[t] = (x[t] - mean) / sqrt(var + eps) * w + b over rows of `cols`
void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int cols, float eps) {
    for (int t = 0; t < n; ++t) {
        const float* r = x + (size_t) t * cols;
        double mean = 0, var = 0;
        for (int i = 0; i < cols; ++i) mean += r[i];
        mean /= cols;
        for (int i = 0; i < cols; ++i) var += (r[i] - mean) * (r[i] - mean);
        const float inv = (float) (1.0 / std::sqrt(var / cols + (double) eps)), m = (float) mean;
        float* o = y + (size_t) t * cols;
        for (int i = 0; i < cols; ++i) o[i] = (r[i] - m) * inv * w[i] + b[i];
    }
}

void add_bias(float* y, const float* b, int n, int cols) {
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < cols; ++i) y[(size_t) t * cols + i] += b[i];
}

float gelu_tanh(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

// out[q][h * hd ..] = softmax_k(Q[q][h] . K[k][h] * scale) V[k][h]: nq queries over nk keys, `heads` heads of `hd`. A head
// is two products around a row softmax: the scores Q_h K_h^T, then the probabilities times V_h.
void attention(const float* Q, const float* K, const float* V, float* out, int nq, int nk, int heads, int hd, int threads) {
    const float scale = 1.0f / std::sqrt((float) hd);
    const int width = heads * hd;
    std::vector<float> qh((size_t) nq * hd), kh((size_t) nk * hd), vt((size_t) hd * nk), p((size_t) nq * nk), oh((size_t) nq * hd);
    for (int h = 0; h < heads; ++h) {
        for (int q = 0; q < nq; ++q) std::copy_n(Q + (size_t) q * width + (size_t) h * hd, hd, qh.data() + (size_t) q * hd);
        for (int k = 0; k < nk; ++k) {
            std::copy_n(K + (size_t) k * width + (size_t) h * hd, hd, kh.data() + (size_t) k * hd);
            for (int i = 0; i < hd; ++i) vt[(size_t) i * nk + k] = V[(size_t) k * width + (size_t) h * hd + i];
        }
        vision::gemm_f32w(qh.data(), kh.data(), p.data(), nq, nk, hd, threads);
        vision::vision_parallel_for(nq, threads, [&](int lo, int hi) {
            for (int q = lo; q < hi; ++q) {
                float* r = p.data() + (size_t) q * nk;
                float mx = -INFINITY;
                for (int k = 0; k < nk; ++k) mx = std::max(mx, r[k] *= scale);
                double sum = 0;
                for (int k = 0; k < nk; ++k) sum += (r[k] = std::exp(r[k] - mx));
                const float inv = (float) (1.0 / sum);
                for (int k = 0; k < nk; ++k) r[k] *= inv;
            }
        });
        vision::gemm_f32w(p.data(), vt.data(), oh.data(), nq, hd, nk, threads);
        for (int q = 0; q < nq; ++q) std::copy_n(oh.data() + (size_t) q * hd, hd, out + (size_t) q * width + (size_t) h * hd);
    }
}

}  // namespace

std::vector<int> position_buckets(int n) {
    // the bucket edges k / 70 as torch.arange(1 / 70, 1, 1 / 70) rounds them to float32, and the patches' left edges
    // i / n as torch.arange(0, 1 - 1e-6, float32(1 / n)) does: a count of the edges at or below each
    const double first = 1.0 / kVisionTable;
    const int edges = (int) std::ceil((1.0 - first) / first);
    const double step = (double) (1.0f / (float) n);
    std::vector<int> out((size_t) n);
    for (int i = 0; i < n; ++i) {
        const float x = (float) (0.0 + (double) i * step);
        int b = 0;
        while (b < edges && (float) (first + (double) b * first) <= x) ++b;
        out[(size_t) i] = b;
    }
    return out;
}

void sincos_position(int x, int y, int n_embd, float* out) {
    const int q = n_embd / 4;
    for (int k = 0; k < q; ++k) {
        const float omega = 1.0f / std::pow(10000.0f, (float) k / (float) q);
        const float ax = (float) x * omega, ay = (float) y * omega;
        out[k] = std::sin(ax), out[q + k] = std::cos(ax);
        out[2 * q + k] = std::sin(ay), out[3 * q + k] = std::cos(ay);
    }
}

std::vector<vision::Image> plan_pictures(const vision::Image& src, const ImagePlan& plan) {
    std::vector<vision::Image> out;
    out.push_back(vision::resize_bicubic_to(src, plan.ow, plan.oh));
    if (plan.slices() == 0) return out;
    const vision::Image whole = vision::resize_bicubic_to(src, plan.rw, plan.rh);
    const int sw = plan.slice_w(), sh = plan.slice_h();
    for (int r = 0; r < plan.rows; ++r)
        for (int c = 0; c < plan.cols; ++c) {
            vision::Image s;
            s.w = sw, s.h = sh;
            s.rgb.resize((size_t) sw * sh * 3);
            for (int y = 0; y < sh; ++y)
                std::copy_n(whole.rgb.data() + ((size_t) (r * sh + y) * whole.w + (size_t) c * sw) * 3, (size_t) sw * 3,
                            s.rgb.data() + (size_t) y * sw * 3);
            out.push_back(std::move(s));
        }
    return out;
}

std::vector<float> patch_rows(const vision::Image& img) {
    const int gw = img.w / kPatch, gh = img.h / kPatch;
    std::vector<float> out((size_t) gw * gh * kPatchValues);
    for (int py = 0; py < gh; ++py)
        for (int px = 0; px < gw; ++px) {
            float* r = out.data() + ((size_t) py * gw + px) * kPatchValues;
            for (int c = 0; c < 3; ++c)
                for (int y = 0; y < kPatch; ++y)
                    for (int x = 0; x < kPatch; ++x)
                        r[(c * kPatch + y) * kPatch + x] =
                            ((float) img.rgb[((size_t) (py * kPatch + y) * img.w + (size_t) (px * kPatch + x)) * 3 + c] / 255.0f - 0.5f) / 0.5f;
        }
    return out;
}

bool VisionReference::init(const OmniSection& s, int n_embd, int threads, std::string& err) {
    const int E = kVisionWidth, F = kVisionMlp, D = n_embd;
    n_embd_ = n_embd;
    threads_ = threads > 0 ? threads : (int) std::max(1u, std::thread::hardware_concurrency());
    if (D < 4 || D % 4 || D % kResamplerHeads) {
        err = "the resampler's width must be whole heads and quarters";
        return false;
    }
    const auto w = [&](const std::string& name, std::initializer_list<int64_t> shape) -> const uint16_t* {
        const OmniSection::Tensor* t = err.empty() ? s.find(name, shape, err) : nullptr;
        return t ? t->data : nullptr;
    };
    const auto f = [&](const std::string& name, int64_t n, std::vector<float>& out) {
        if (err.empty()) s.floats(name, {n}, out, err);
    };
    err.clear();
    wpatch_ = w("vpm.embeddings.patch_embedding.weight", {E, 3, kPatch, kPatch});
    f("vpm.embeddings.patch_embedding.bias", E, bpatch_);
    pos_ = w("vpm.embeddings.position_embedding.weight", {kVisionTable * kVisionTable, E});
    layers_.assign((size_t) kVisionLayers, Layer{});
    for (int l = 0; l < kVisionLayers; ++l) {
        Layer& y = layers_[(size_t) l];
        const std::string b = "vpm.encoder.layers." + std::to_string(l) + ".";
        f(b + "layer_norm1.weight", E, y.ln1w), f(b + "layer_norm1.bias", E, y.ln1b);
        f(b + "layer_norm2.weight", E, y.ln2w), f(b + "layer_norm2.bias", E, y.ln2b);
        y.wq = w(b + "self_attn.q_proj.weight", {E, E}), f(b + "self_attn.q_proj.bias", E, y.bq);
        y.wk = w(b + "self_attn.k_proj.weight", {E, E}), f(b + "self_attn.k_proj.bias", E, y.bk);
        y.wv = w(b + "self_attn.v_proj.weight", {E, E}), f(b + "self_attn.v_proj.bias", E, y.bv);
        y.wo = w(b + "self_attn.out_proj.weight", {E, E}), f(b + "self_attn.out_proj.bias", E, y.bo);
        y.w1 = w(b + "mlp.fc1.weight", {F, E}), f(b + "mlp.fc1.bias", F, y.b1);
        y.w2 = w(b + "mlp.fc2.weight", {E, F}), f(b + "mlp.fc2.bias", E, y.b2);
    }
    f("vpm.post_layernorm.weight", E, postw_), f("vpm.post_layernorm.bias", E, postb_);
    if (err.empty()) s.floats("resampler.query", {kImageRows, D}, query_, err);
    kv_ = w("resampler.kv_proj.weight", {D, E});
    in_w_ = w("resampler.attn.in_proj_weight", {3 * D, D}), f("resampler.attn.in_proj_bias", 3 * D, in_b_);
    out_w_ = w("resampler.attn.out_proj.weight", {D, D}), f("resampler.attn.out_proj.bias", D, out_b_);
    f("resampler.ln_q.weight", D, lnqw_), f("resampler.ln_q.bias", D, lnqb_);
    f("resampler.ln_kv.weight", D, lnkw_), f("resampler.ln_kv.bias", D, lnkb_);
    f("resampler.ln_post.weight", D, lnpw_), f("resampler.ln_post.bias", D, lnpb_);
    const uint16_t* proj = w("resampler.proj", {D, D});
    if (!err.empty()) return false;
    proj_t_.resize((size_t) D * D);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) proj_t_[(size_t) j * D + i] = proj[(size_t) i * D + j];
    return true;
}

bool VisionReference::encode(const vision::Image& img, std::vector<float>& rows, std::string& err, const VisionTap& tap) const {
    const int E = kVisionWidth, F = kVisionMlp, D = n_embd_, th = threads_;
    if (img.w < kPatch || img.h < kPatch || img.w % kPatch || img.h % kPatch || img.rgb.size() != (size_t) img.w * img.h * 3) {
        err = "a picture that is not whole patches";
        return false;
    }
    const int gw = img.w / kPatch, gh = img.h / kPatch, n = gw * gh;
    const auto gemm = [&](const float* X, const uint16_t* W, float* Y, int M, int N, int K) { vision::gemm_bf16w(X, W, Y, M, N, K, th, false); };
    // the patches, their embedding and position
    std::vector<float> x((size_t) n * E), h((size_t) n * E), q((size_t) n * E), k((size_t) n * E), v((size_t) n * E), a((size_t) n * E),
        g((size_t) n * F);
    {
        const std::vector<float> patches = patch_rows(img);
        gemm(patches.data(), wpatch_, x.data(), n, E, kPatchValues);
        const std::vector<int> by = position_buckets(gh), bx = position_buckets(gw);
        for (int t = 0; t < n; ++t) {
            const uint16_t* p = pos_ + ((size_t) by[(size_t) (t / gw)] * kVisionTable + (size_t) bx[(size_t) (t % gw)]) * E;
            float* r = x.data() + (size_t) t * E;
            for (int i = 0; i < E; ++i) r[i] += bpatch_[(size_t) i] + bf16_to_f32(p[i]);
        }
    }
    if (tap) tap("embed", x.data(), x.size());
    for (int l = 0; l < kVisionLayers; ++l) {
        const Layer& y = layers_[(size_t) l];
        layer_norm(x.data(), y.ln1w.data(), y.ln1b.data(), h.data(), n, E, kLnEps);
        gemm(h.data(), y.wq, q.data(), n, E, E), add_bias(q.data(), y.bq.data(), n, E);
        gemm(h.data(), y.wk, k.data(), n, E, E), add_bias(k.data(), y.bk.data(), n, E);
        gemm(h.data(), y.wv, v.data(), n, E, E), add_bias(v.data(), y.bv.data(), n, E);
        attention(q.data(), k.data(), v.data(), a.data(), n, n, kVisionHeads, kVisionHeadDim, th);
        gemm(a.data(), y.wo, h.data(), n, E, E);
        for (size_t i = 0; i < x.size(); ++i) x[i] += h[i] + y.bo[i % (size_t) E];
        layer_norm(x.data(), y.ln2w.data(), y.ln2b.data(), h.data(), n, E, kLnEps);
        gemm(h.data(), y.w1, g.data(), n, F, E);
        for (size_t i = 0; i < g.size(); ++i) g[i] = gelu_tanh(g[i] + y.b1[i % (size_t) F]);
        gemm(g.data(), y.w2, h.data(), n, E, F);
        for (size_t i = 0; i < x.size(); ++i) x[i] += h[i] + y.b2[i % (size_t) E];
        if (tap) tap("layer." + std::to_string(l), x.data(), x.size());
    }
    layer_norm(x.data(), postw_.data(), postb_.data(), h.data(), n, E, kLnEps);
    if (tap) tap("tower", h.data(), h.size());

    // the resampler: the queries over the tower's rows, a position on the keys alone
    std::vector<float> kv((size_t) n * D), key((size_t) n * D), K((size_t) n * D), V((size_t) n * D), Q((size_t) kImageRows * D),
        qn((size_t) kImageRows * D), o((size_t) kImageRows * D), o2((size_t) kImageRows * D), pos((size_t) D);
    gemm(h.data(), kv_, key.data(), n, D, E);
    layer_norm(key.data(), lnkw_.data(), lnkb_.data(), kv.data(), n, D, 1e-6f);
    for (int t = 0; t < n; ++t) {
        sincos_position(t % gw, t / gw, D, pos.data());
        for (int i = 0; i < D; ++i) key[(size_t) t * D + i] = kv[(size_t) t * D + i] + pos[(size_t) i];
    }
    layer_norm(query_.data(), lnqw_.data(), lnqb_.data(), qn.data(), kImageRows, D, 1e-6f);
    gemm(qn.data(), in_w_, Q.data(), kImageRows, D, D), add_bias(Q.data(), in_b_.data(), kImageRows, D);
    gemm(key.data(), in_w_ + (size_t) D * D, K.data(), n, D, D), add_bias(K.data(), in_b_.data() + D, n, D);
    gemm(kv.data(), in_w_ + (size_t) 2 * D * D, V.data(), n, D, D), add_bias(V.data(), in_b_.data() + 2 * D, n, D);
    attention(Q.data(), K.data(), V.data(), o.data(), kImageRows, n, kResamplerHeads, D / kResamplerHeads, th);
    gemm(o.data(), out_w_, o2.data(), kImageRows, D, D), add_bias(o2.data(), out_b_.data(), kImageRows, D);
    layer_norm(o2.data(), lnpw_.data(), lnpb_.data(), o.data(), kImageRows, D, 1e-6f);
    rows.resize((size_t) kImageRows * D);
    gemm(o.data(), proj_t_.data(), rows.data(), kImageRows, D, D);
    if (tap) tap("out", rows.data(), rows.size());
    return true;
}

}  // namespace basalt::models::minicpmo
