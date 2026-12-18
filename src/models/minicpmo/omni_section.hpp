// src/models/minicpmo/omni_section.hpp - one of the pack's omni/* sections (omni/vision, omni/audio, omni/tts): a
// safetensors file image, the checkpoint's tensors under their own names, BF16 as stored (docs/model-file/minicpmo.md).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::minicpmo {

/// The section held in memory, and its tensors by name.
class OmniSection {
public:
    struct Tensor {
        std::vector<int64_t> shape;
        const uint16_t* data = nullptr;   ///< BF16 bits, row-major
        size_t count = 0;                 ///< values
    };

    /// Reads the whole section. False with `err` when it is missing, is no safetensors image or holds a tensor that is not BF16.
    bool open(const core::FileRange& section, std::string& err);
    /// The tensor `name` when it has exactly `shape`; else nullptr with `err` naming it.
    const Tensor* find(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const;
    /// The same, widened to fp32 (norm weights, biases, small tables).
    bool floats(const std::string& name, std::initializer_list<int64_t> shape, std::vector<float>& out, std::string& err) const;
    /// The tensor `name`, or nullptr.
    const Tensor* tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    size_t bytes() const { return bytes_.size(); }
    size_t tensors() const { return tensors_.size(); }

private:
    std::vector<uint8_t> bytes_;
    std::map<std::string, Tensor> tensors_;
};

/// A BF16 value's bits widened to fp32 (exact).
inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace basalt::models::minicpmo
