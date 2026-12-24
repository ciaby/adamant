// src/models/qwen4exp/serve/tp_prompt_coord.hpp - forwarding alias for core::TpChunkBarrier / run_tp_prompt_pair.
#pragma once

#if BASALT_CUDA_CC >= 120
#include "basalt/core/tp_prompt_coord.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::core::TpChunkBarrier;
using basalt::core::run_tp_prompt_pair;

}  // namespace basalt::models::qwen4exp::serve
#endif
