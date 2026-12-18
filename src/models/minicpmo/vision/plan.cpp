// src/models/minicpmo/vision/plan.cpp - see plan.hpp. The arithmetic is the processor's (processing_minicpmo.py), in the
// order and the types Python computes it in.
#include "models/minicpmo/vision/plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace basalt::models::minicpmo {
namespace {

// max(round(length / unit) * unit, unit); Python's round goes to the even neighbour on a half
double ensure_divide(double length, int unit) { return std::max(std::nearbyint(length / unit) * unit, (double) unit); }

// find_best_resize: a w x h picture at about kScale^2 of area when it is larger (or `upscale`), each side on the patch grid
void best_resize(double w, double h, bool upscale, int& bw, int& bh) {
    if (w * h > (double) kScale * kScale || upscale) {
        const double r = w / h;
        h = std::trunc(kScale / std::sqrt(r));
        w = std::trunc(h * r);
    }
    bw = (int) ensure_divide(w, kPatch);
    bh = (int) ensure_divide(h, kPatch);
}

}  // namespace

bool plan_image(int w, int h, int max_slices, ImagePlan& p, std::string& err) {
    p = ImagePlan{};
    if (w < 1 || h < 1) {
        err = "an empty picture";
        return false;
    }
    // get_sliced_grid: the number of slices from the area, then the grid of one of the three counts around it whose
    // aspect is nearest the picture's
    const double log_ratio = std::log((double) w / h);
    const double ratio = (double) w * h / ((double) kScale * kScale);
    const int64_t multiple = std::min<int64_t>((int64_t) std::ceil(ratio), max_slices);
    if (multiple > 1) {
        double best = std::numeric_limits<double>::infinity();
        for (const int64_t n : {multiple - 1, multiple, multiple + 1}) {
            if (n == 1 || n > max_slices) continue;
            for (int64_t m = 1; m <= n; ++m) {
                if (n % m) continue;
                const double e = std::fabs(log_ratio - std::log((double) m / (double) (n / m)));
                if (e < best) best = e, p.cols = (int) m, p.rows = (int) (n / m);
            }
        }
    }
    if (p.slices() == 0) {   // the overview alone, a small picture scaled up to the area
        best_resize(w, h, true, p.ow, p.oh);
        return true;
    }
    best_resize(w, h, false, p.ow, p.oh);
    // get_refine_size: each side to a multiple of its slices, a slice at about the area, the picture that many slices
    const double gw = ensure_divide(w, p.cols) / p.cols, gh = ensure_divide(h, p.rows) / p.rows;
    int sw = 0, sh = 0;
    best_resize(gw, gh, true, sw, sh);
    p.rw = sw * p.cols;
    p.rh = sh * p.rows;
    return true;
}

std::vector<BlockItem> block_layout(const ImagePlan& p) {
    std::vector<BlockItem> out;
    out.push_back({BlockRow::ImageOpen, 0});
    out.push_back({BlockRow::Picture, 0});
    out.push_back({BlockRow::ImageClose, 0});
    for (int r = 0; r < p.rows; ++r) {
        if (r > 0) out.push_back({BlockRow::Newline, 0});
        for (int c = 0; c < p.cols; ++c) {
            out.push_back({BlockRow::SliceOpen, 0});
            out.push_back({BlockRow::Picture, 1 + r * p.cols + c});
            out.push_back({BlockRow::SliceClose, 0});
        }
    }
    return out;
}

}  // namespace basalt::models::minicpmo
