// src/models/minicpmo/vision/reference_tool.cpp - minicpmo_vision_ref: a picture through the CPU reference of the vision
// modules, from a real pack (not a ctest: it needs the pack).
//   minicpmo_vision_ref PACK.basalt IMAGE OUT [--max-slices N] [--tower FILE]
// OUT gets the rows of every picture the plan cuts (the overview, then the slices in raster order) as raw fp32
// [pictures][64][width]; --tower FILE the tower's rows of the overview [patches][1152]. The plan goes to standard output.
// port/verify/vision_ref_check.py holds both against the checkpoint's own modules.
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/minicpmo/vision/reference.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::minicpmo;

namespace {

bool read_file(const char* path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool write_floats(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (v.size() * sizeof(float)));
    return (bool) f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        log::raw("usage: minicpmo_vision_ref PACK.basalt IMAGE OUT [--max-slices N] [--tower FILE]\n");
        return 2;
    }
    int max_slices = kMaxSlices;
    std::string tower_path;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--max-slices")) max_slices = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--tower")) tower_path = argv[i + 1];
    }
    std::string err;
    core::ModelFile file;
    OmniSection section;
    if (!file.open(argv[1], err) || !section.open(file.range("omni/vision"), err)) {
        log::error("basalt minicpmo vision", "%s: %s", argv[1], err.c_str());
        return 1;
    }
    const OmniSection::Tensor* query = section.tensor("resampler.query");
    if (!query || query->shape.size() != 2) {
        log::error("basalt minicpmo vision", "%s: omni/vision has no resampler.query", argv[1]);
        return 1;
    }
    VisionReference ref;
    if (!ref.init(section, (int) query->shape[1], 0, err)) {
        log::error("basalt minicpmo vision", "%s: %s", argv[1], err.c_str());
        return 1;
    }
    std::vector<uint8_t> bytes;
    vision::Image img;
    ImagePlan plan;
    if (!read_file(argv[2], bytes) || !vision::decode_image(bytes.data(), bytes.size(), img, err) ||
        !plan_image(img.w, img.h, max_slices, plan, err)) {
        log::error("basalt minicpmo vision", "%s: %s", argv[2], err.empty() ? "cannot read it" : err.c_str());
        return 1;
    }
    std::printf("picture %d x %d: overview %d x %d, slices %d x %d of %d x %d, %d pictures, a block of %d rows\n", img.w, img.h, plan.ow,
                plan.oh, plan.cols, plan.rows, plan.slice_w(), plan.slice_h(), plan.pictures(), plan.block_rows());
    std::vector<float> all, tower;
    const auto t0 = std::chrono::steady_clock::now();
    int at = 0;
    for (const vision::Image& p : plan_pictures(img, plan)) {
        std::vector<float> rows;
        const VisionTap tap = [&](const std::string& name, const float* d, size_t n) {
            if (at == 0 && name == "tower") tower.assign(d, d + n);
        };
        if (!ref.encode(p, rows, err, tap)) {
            log::error("basalt minicpmo vision", "picture %d: %s", at, err.c_str());
            return 1;
        }
        all.insert(all.end(), rows.begin(), rows.end());
        ++at;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d pictures in %.0f ms on the CPU\n", at, ms);
    if (!write_floats(argv[3], all) || (!tower_path.empty() && !write_floats(tower_path, tower))) {
        log::error("basalt minicpmo vision", "cannot write the output");
        return 1;
    }
    return 0;
}
