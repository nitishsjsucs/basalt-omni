// src/models/minicpmo/adapter.hpp - the minicpmo adapter: the factory the engine's model registry calls.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::minicpmo {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::minicpmo
