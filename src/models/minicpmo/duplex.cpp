// src/models/minicpmo/duplex.cpp - see duplex.hpp. The order of every step is the checkpoint's (StreamDecoder.decode and
// top_k_top_p_filtering in utils.py, MiniCPMODuplex.streaming_generate in modeling_minicpmo.py).
#include "models/minicpmo/duplex.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace basalt::models::minicpmo {
namespace {

constexpr double kOut = -std::numeric_limits<double>::infinity();

// the token at `u` of a distribution walked in token order: the first whose cumulative probability passes u * total
int pick(const std::vector<std::pair<int, double>>& p, double u) {
    double total = 0;
    for (const auto& e : p) total += e.second;
    double c = 0;
    for (const auto& e : p) {
        c += e.second;
        if (u * total < c) return e.first;
    }
    return p.empty() ? -1 : p.back().first;
}

}  // namespace

DuplexSampler::DuplexSampler(int chunk_eos, std::vector<int> forbidden, DuplexSettings s)
    : chunk_eos_(chunk_eos), forbidden_(std::move(forbidden)), s_(s) {
    forbidden_.push_back(chunk_eos);   // the decoder adds it to its own list
}

std::vector<std::pair<int, double>> DuplexSampler::filtered(const float* logits, int n) const {
    std::vector<double> x(logits, logits + n);
    for (const int t : forbidden_)
        if (t >= 0 && t < n) x[(size_t) t] = kOut;
    {   // the penalty: each distinct token among the last `window` drawn, once
        std::vector<int> recent(drawn_.end() - std::min<ptrdiff_t>((ptrdiff_t) drawn_.size(), s_.window), drawn_.end());
        std::sort(recent.begin(), recent.end());
        recent.erase(std::unique(recent.begin(), recent.end()), recent.end());
        if (s_.repetition != 1.0f)
            for (const int t : recent)
                if (t >= 0 && t < n) x[(size_t) t] /= (double) s_.repetition;
    }
    for (double& v : x) v /= (double) s_.temperature;
    // top-k: what is below the k-th largest logit goes (its ties stay)
    if (s_.top_k > 0) {
        std::vector<double> sorted = x;
        const int k = std::min(s_.top_k, n);
        std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<double>());
        const double kth = sorted[(size_t) (k - 1)];
        for (double& v : x)
            if (v < kth) v = kOut;
    }
    // top-p over what is left, in descending order: a token goes when the cumulative probability before it is past top-p
    std::vector<int> order;
    for (int t = 0; t < n; ++t)
        if (x[(size_t) t] != kOut) order.push_back(t);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return x[(size_t) a] > x[(size_t) b]; });
    if (s_.top_p > 0.f && !order.empty()) {
        const double mx = x[(size_t) order[0]];
        double total = 0;
        for (const int t : order) total += std::exp(x[(size_t) t] - mx);
        double c = 0;
        size_t keep = order.size();
        for (size_t i = 0; i < order.size(); ++i) {
            if (i > 0 && c > (double) s_.top_p) {
                keep = i;
                break;
            }
            c += std::exp(x[(size_t) order[i]] - mx) / total;
        }
        for (size_t i = keep; i < order.size(); ++i) x[(size_t) order[i]] = kOut;
        order.resize(keep);
    }
    std::sort(order.begin(), order.end());
    std::vector<std::pair<int, double>> out;
    if (order.empty()) return out;
    double mx = kOut, total = 0;
    for (const int t : order) mx = std::max(mx, x[(size_t) t]);
    for (const int t : order) total += std::exp(x[(size_t) t] - mx);
    for (const int t : order) out.emplace_back(t, std::exp(x[(size_t) t] - mx) / total);
    return out;
}

int DuplexSampler::draw(const float* logits, int n, double u1, double u2) {
    {   // the first draw: the row as it is; only <|chunk_eos|> is taken from it
        double mx = kOut, total = 0, c = 0;
        for (int t = 0; t < n; ++t) mx = std::max(mx, (double) logits[t]);
        for (int t = 0; t < n; ++t) total += std::exp((double) logits[t] - mx);
        int first = n - 1;
        for (int t = 0; t < n; ++t) {
            c += std::exp((double) logits[t] - mx);
            if (u1 * total < c) {
                first = t;
                break;
            }
        }
        if (first == chunk_eos_) return chunk_eos_;
    }
    const int t = pick(filtered(logits, n), u2);
    if (t >= 0) drawn_.push_back(t);
    return t;
}

DuplexDriver::DuplexDriver(DuplexIds ids, DuplexSampler sampler, int n_vocab) : ids_(ids), sampler_(std::move(sampler)), n_vocab_(n_vocab) {}

bool DuplexDriver::write_unit(const float* pending, DuplexFeed& feed, const std::vector<double>& uniform, size_t& used, DuplexUnit& out,
                              std::string& err) {
    out = DuplexUnit{};
    const float* logits = pending;
    const float* none = nullptr;
    const int budget = sampler_.settings().budget;
    for (int j = 0; j < budget; ++j) {
        if (j == budget - 1) {   // the budget: the chunk ends here
            if (!feed.feed(ids_.chunk_eos, false, none, err)) return false;
            out.read.push_back(ids_.chunk_eos);
            break;
        }
        if (used + 2 > uniform.size()) {
            err = "the unit's draws ran out of numbers";
            return false;
        }
        int token = sampler_.draw(logits, n_vocab_, uniform[used], uniform[used + 1]);
        used += 2;
        if (token < 0) {
            err = "a row of logits with nothing left to draw";
            return false;
        }
        if (token == ids_.listen && !turn_ended_) token = ids_.tts_bos;   // no listening inside a turn
        out.listen = token == ids_.listen;
        if (token == ids_.listen || token == ids_.chunk_eos || token == ids_.chunk_tts_eos) {   // a terminator is read back, and ends the unit
            if (!feed.feed(token, false, none, err)) return false;
            out.read.push_back(token);
            break;
        }
        turn_ended_ = false;
        if (token != ids_.speak) out.text.push_back(token);
        if (!feed.feed(token, true, logits, err)) return false;
        out.read.push_back(token);
        out.end_of_turn = token == ids_.turn_eos;
        if (out.end_of_turn) turn_ended_ = true;
        if (j != 0) out.spoken.push_back(token);
    }
    if (!feed.feed(ids_.unit_close, false, none, err)) return false;
    out.read.push_back(ids_.unit_close);
    return true;
}

std::vector<DuplexRead> duplex_reads(int unit_open, const int image_ids[4], const std::vector<bool>& slices, bool sound, bool text) {
    using Kind = DuplexRead::Kind;
    std::vector<DuplexRead> out;
    out.push_back({Kind::Token, unit_open, 0, false});
    for (size_t i = 0; i < slices.size(); ++i) {
        const int at = slices[i] ? 2 : 0;
        out.push_back({Kind::Token, image_ids[at], 0, false});
        out.push_back({Kind::Picture, -1, (int) i, false});
        out.push_back({Kind::Token, image_ids[at + 1], 0, !sound && i + 1 == slices.size()});
    }
    if (sound) out.push_back({Kind::Audio, -1, 0, true});
    if (text) out.push_back({Kind::Text, -1, 0, !sound && slices.empty()});
    return out;
}

bool parse_token_ranges(const std::string& text, int n_vocab, std::vector<int>& ids) {
    ids.clear();
    size_t at = 0;
    const auto number = [&](int64_t& v) {
        const size_t from = at;
        for (v = 0; at < text.size() && text[at] >= '0' && text[at] <= '9' && v <= n_vocab; ++at) v = v * 10 + (text[at] - '0');
        return at > from;
    };
    while (at < text.size()) {
        int64_t first = 0, last = 0;
        if (!number(first)) return false;
        last = first;
        if (at < text.size() && text[at] == '-') {
            ++at;
            if (!number(last)) return false;
        }
        if (last < first || last >= n_vocab || (!ids.empty() && first <= ids.back())) return false;
        for (int64_t t = first; t <= last; ++t) ids.push_back((int) t);
        if (at < text.size() && text[at++] != ' ') return false;
    }
    return true;
}

std::pair<int64_t, int64_t> DuplexWindow::unit(int64_t positions) {
    if (positions > 0) units_.push_back(positions);
    int64_t now = length();
    if (now <= high_) return {prefix_, 0};
    int64_t gone = 0;
    size_t n = 0;
    while (now - gone > low_ && n < units_.size()) gone += units_[n++];
    units_.erase(units_.begin(), units_.begin() + (ptrdiff_t) n);
    return {prefix_, gone};
}

std::pair<int64_t, int64_t> DuplexWindow::room(int64_t need, int64_t limit) {
    int64_t now = length(), gone = 0;
    size_t n = 0;
    while (now - gone + need > limit && n < units_.size()) gone += units_[n++];
    units_.erase(units_.begin(), units_.begin() + (ptrdiff_t) n);
    return {prefix_, gone};
}

int64_t DuplexWindow::length() const {
    int64_t n = prefix_;
    for (const int64_t u : units_) n += u;
    return n;
}

}  // namespace basalt::models::minicpmo
