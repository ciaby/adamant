// src/models/museglimmer_gguf/adapter.hpp - the GGUF-quantized Muse Glimmer adapter factory.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::museglimmer_gguf {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::museglimmer_gguf
