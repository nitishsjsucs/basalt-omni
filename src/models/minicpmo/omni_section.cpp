// src/models/minicpmo/omni_section.cpp - see omni_section.hpp.
#include "models/minicpmo/omni_section.hpp"

#include <cstring>

namespace basalt::models::minicpmo {

bool OmniSection::open(const core::FileRange& section, std::string& err) {
    tensors_.clear();
    if (section.empty() || section.bytes < 16) {
        err = "the pack has no such omni section (a pack converted with --llm-only carries the language model alone)";
        return false;
    }
    if (!core::read_range(section, bytes_, err)) return false;
    uint64_t n = 0;
    std::memcpy(&n, bytes_.data(), 8);
    if (n < 2 || n > bytes_.size() - 8) {
        err = "an omni section that is no safetensors image";
        return false;
    }
    core::Json head;
    if (!core::parse_json(reinterpret_cast<const char*>(bytes_.data()) + 8, (size_t) n, head, err) || !head.is_object()) {
        err = "an omni section with an unreadable header: " + err;
        return false;
    }
    const uint64_t base = 8 + n, room = bytes_.size() - base;
    for (const auto& [name, t] : head.members) {
        if (name == "__metadata__") continue;
        const core::Json *dtype = t.get("dtype"), *shape = t.get("shape"), *at = t.get("data_offsets");
        if (!dtype || !dtype->is_string() || !shape || !shape->is_array() || !at || !at->is_array() || at->items.size() != 2) {
            err = "an omni section whose tensor " + name + " is malformed";
            return false;
        }
        if (dtype->s != "BF16") {
            err = "omni tensor " + name + " is " + dtype->s + ", not BF16";
            return false;
        }
        Tensor r;
        uint64_t count = 1;
        if (shape->count != shape->items.size()) {
            err = "omni tensor " + name + " has too many dimensions";
            return false;
        }
        for (const core::Json& d : shape->items) {
            r.shape.push_back(d.i64());
            count *= d.u64();
        }
        const uint64_t a = at->items[0].u64(), b = at->items[1].u64();
        if (a > b || b > room || b - a != count * 2 || (base + a) % 2 != 0) {
            err = "omni tensor " + name + " does not lie in its section";
            return false;
        }
        r.data = reinterpret_cast<const uint16_t*>(bytes_.data() + base + a);
        r.count = (size_t) count;
        tensors_.emplace(name, std::move(r));
    }
    return true;
}

const OmniSection::Tensor* OmniSection::find(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        err = "omni tensor " + name + " is missing";
        return nullptr;
    }
    if (it->second.shape != std::vector<int64_t>(shape)) {
        std::string got, want;
        for (const int64_t d : it->second.shape) got += (got.empty() ? "" : " x ") + std::to_string(d);
        for (const int64_t d : shape) want += (want.empty() ? "" : " x ") + std::to_string(d);
        err = "omni tensor " + name + " is " + got + ", not " + want;
        return nullptr;
    }
    return &it->second;
}

bool OmniSection::floats(const std::string& name, std::initializer_list<int64_t> shape, std::vector<float>& out, std::string& err) const {
    const Tensor* t = find(name, shape, err);
    if (!t) return false;
    out.resize(t->count);
    for (size_t i = 0; i < t->count; ++i) out[i] = bf16_to_f32(t->data[i]);
    return true;
}

}  // namespace basalt::models::minicpmo
