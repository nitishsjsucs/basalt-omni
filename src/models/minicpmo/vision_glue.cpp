// src/models/minicpmo/vision_glue.cpp - [vision] the model's image input: the vision modules staged with --vision, and a
// picture turned into its block of rows (vision/plan.hpp): each of the pictures the plan cuts gives 64 rows, between the
// text model's own embedding rows of the wrapper tokens.
#include "models/minicpmo/model.hpp"

#include "basalt/log.hpp"
#include "basalt/vision/preprocess.hpp"

#include <algorithm>

namespace basalt::models::minicpmo {

// The vision modules run on the CPU, in the reference's arithmetic (vision/reference.hpp): they take no card memory.
bool MiniCpmModel::stage_vision(std::string& err) {
    const Geometry& g = pack_.geo;
    if (!g.names_image_tokens()) {
        err = "this pack does not name the tokens around a picture's rows (minicpmo.vision.*): convert it again";
        return false;
    }
    if (!vision_section_.open(pack_.file.range("omni/vision"), err) || !vision_.init(vision_section_, g.n_embd, 0, err)) return false;
    // the wrapper tokens' rows, from the embedding in the file: BF16 widened
    const TensorRef* t = pack_.find("token_embd.weight");
    const int ids[kWrapRows] = {g.image_open, g.image_close, g.slice_open, g.slice_close, g.newline};
    std::vector<uint16_t> row((size_t) g.n_embd);
    wrap_rows_.resize((size_t) kWrapRows * g.n_embd);
    for (int i = 0; i < kWrapRows; ++i) {
        const core::FileRange r(pack_.file.path(), t->offset, t->bytes);
        if (!core::read_range_at(r, (uint64_t) ids[i] * g.n_embd * 2, row.data(), (uint64_t) g.n_embd * 2, err)) return false;
        for (int c = 0; c < g.n_embd; ++c) wrap_rows_[(size_t) i * g.n_embd + c] = bf16_to_f32(row[(size_t) c]);
    }
    vision_on_ = true;
    basalt::log::info("basalt minicpmo", "vision: the tower and the resampler on the CPU (%.2f GiB in RAM), up to %d slices a picture",
                      (double) vision_section_.bytes() / (double) (1ull << 30), kMaxSlices);
    return true;
}

bool MiniCpmModel::encode_pictures(const uint8_t* data, size_t bytes, int max_slices, std::vector<std::vector<float>>& pictures,
                                   std::string& err, ImagePlan* plan_out) const {
    if (!vision_on_) {
        err = "started without --vision";
        return false;
    }
    vision::Image img;
    ImagePlan plan;
    if (!vision::decode_image(data, bytes, img, err) || !plan_image(img.w, img.h, max_slices, plan, err)) return false;
    pictures.clear();
    for (const vision::Image& p : plan_pictures(img, plan)) {
        pictures.emplace_back();
        if (!vision_.encode(p, pictures.back(), err)) return false;
    }
    if (plan_out) *plan_out = plan;
    return true;
}

bool MiniCpmModel::encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) const {
    ImagePlan plan;
    std::vector<std::vector<float>> pictures;
    if (!encode_pictures(data, bytes, kMaxSlices, pictures, err, &plan)) return false;
    const int E = pack_.geo.n_embd;
    n_rows = plan.block_rows();
    rows.resize((size_t) n_rows * E);
    float* at = rows.data();
    const auto wrap = [&](int i) {
        std::copy_n(wrap_rows_.data() + (size_t) i * E, (size_t) E, at);
        at += E;
    };
    for (const BlockItem& it : block_layout(plan)) {
        switch (it.kind) {
        case BlockRow::ImageOpen: wrap(0); break;
        case BlockRow::ImageClose: wrap(1); break;
        case BlockRow::SliceOpen: wrap(2); break;
        case BlockRow::SliceClose: wrap(3); break;
        case BlockRow::Newline: wrap(4); break;
        case BlockRow::Picture:
            std::copy(pictures[(size_t) it.picture].begin(), pictures[(size_t) it.picture].end(), at);
            at += (size_t) kImageRows * E;
            break;
        }
    }
    if (at != rows.data() + rows.size()) {
        err = "a picture's block of rows is not its plan's";
        return false;
    }
    return true;
}

}  // namespace basalt::models::minicpmo
