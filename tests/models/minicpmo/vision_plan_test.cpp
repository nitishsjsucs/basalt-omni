// tests/models/minicpmo/vision_plan_test.cpp - the slice plan and the tower's position buckets against the checkpoint's own
// code (CPU only).
//   minicpmo_vision_plan_test <tests/data/minicpmo/image_plans.tsv> <tests/data/minicpmo/position_buckets.tsv>
// The first file holds what processing_minicpmo.py's sizing methods give for a sweep of picture sizes at 9 and 1 slices,
// the second the buckets torch gives for every number of patches along a side from 1 to 128.
#include "models/minicpmo/vision/plan.hpp"
#include "models/minicpmo/vision/reference.hpp"

#include <cmath>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using namespace basalt::models::minicpmo;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: minicpmo_vision_plan_test image_plans.tsv position_buckets.tsv\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    int failures = 0, cases = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        int w, h, mx, ow, oh, cols, rows, rw, rh;
        if (!(f >> w >> h >> mx >> ow >> oh >> cols >> rows >> rw >> rh)) {
            std::printf("FAIL: a line that is no case: %s\n", line.c_str());
            ++failures;
            continue;
        }
        ++cases;
        ImagePlan p;
        std::string err;
        if (!plan_image(w, h, mx, p, err) || p.ow != ow || p.oh != oh || p.cols != cols || p.rows != rows || p.rw != rw || p.rh != rh) {
            std::printf("FAIL: %d x %d at %d slices: overview %d x %d, grid %d x %d of %d x %d; the processor: %d x %d, %d x %d of %d x %d\n",
                        w, h, mx, p.ow, p.oh, p.cols, p.rows, p.rw, p.rh, ow, oh, cols, rows, rw, rh);
            ++failures;
            continue;
        }
        // a slice is whole patches, and the block holds each picture's rows between its wrappers
        const bool whole = p.ow % kPatch == 0 && p.oh % kPatch == 0 &&
                           (p.slices() == 0 || (p.rw % p.cols == 0 && p.rh % p.rows == 0 && p.slice_w() % kPatch == 0 && p.slice_h() % kPatch == 0));
        int n = 0, pictures = 0, newlines = 0;
        for (const BlockItem& it : block_layout(p)) {
            n += it.kind == BlockRow::Picture ? kImageRows : 1;
            if (it.kind == BlockRow::Picture && it.picture != pictures++) ++failures;
            newlines += it.kind == BlockRow::Newline;
        }
        if (!whole || n != p.block_rows() || pictures != p.pictures() || newlines != (rows > 1 ? rows - 1 : 0)) {
            std::printf("FAIL: %d x %d at %d slices: the block (%d rows of %d, %d pictures, %d newlines)\n", w, h, mx, n, p.block_rows(), pictures, newlines);
            ++failures;
        }
    }
    {   // a full-HD screen: the overview and 4 x 2 slices, a newline between the two slice rows
        ImagePlan p;
        std::string err;
        const bool ok = plan_image(1920, 1080, kMaxSlices, p, err) && p.cols == 4 && p.rows == 2 && p.block_rows() == 9 * 66 + 1;
        const std::vector<BlockItem> b = block_layout(p);
        if (!ok || b.size() != 28 || b[0].kind != BlockRow::ImageOpen || b[2].kind != BlockRow::ImageClose || b[3].kind != BlockRow::SliceOpen ||
            b[15].kind != BlockRow::Newline || b[16].kind != BlockRow::SliceOpen || b[17].picture != 5) {
            std::printf("FAIL: the block of a 1920 x 1080 picture\n");
            ++failures;
        }
        if (plan_image(0, 10, kMaxSlices, p, err) || err.empty()) {
            std::printf("FAIL: an empty picture is refused\n");
            ++failures;
        }
    }
    {   // the position buckets: the float32 ties fall as torch's do
        std::ifstream bf(argv[2]);
        int sides = 0;
        for (std::string line; std::getline(bf, line);) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream f(line);
            int n = 0;
            f >> n;
            const std::vector<int> got = position_buckets(n);
            bool same = (int) got.size() == n;
            for (int i = 0, want; same && i < n; ++i) same = (f >> want) && want == got[(size_t) i];
            if (!same) {
                std::printf("FAIL: the position buckets of %d patches\n", n);
                ++failures;
            }
            ++sides;
        }
        if (sides != 128) {
            std::printf("FAIL: %d sides of buckets read, the file holds 128\n", sides);
            ++failures;
        }
        // the resampler's position: the column in the first half, the row in the second, sines then cosines
        float pos[16];
        sincos_position(3, 5, 16, pos);
        const float w1 = 1.0f / std::pow(10000.0f, 0.25f);
        const float want[4] = {std::sin(3.0f), std::sin(3.0f * w1), std::cos(3.0f), std::sin(5.0f)};
        if (std::fabs(pos[0] - want[0]) > 1e-6f || std::fabs(pos[1] - want[1]) > 1e-6f || std::fabs(pos[4] - want[2]) > 1e-6f ||
            std::fabs(pos[8] - want[3]) > 1e-6f) {
            std::printf("FAIL: the sin-cos position's layout\n");
            ++failures;
        }
    }
    if (cases < 1000) {
        std::printf("FAIL: %d cases read, the file holds over a thousand\n", cases);
        ++failures;
    }
    std::printf("%d cases, %s\n", cases, failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
