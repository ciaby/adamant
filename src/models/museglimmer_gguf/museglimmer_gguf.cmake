# src/models/museglimmer_gguf/museglimmer_gguf.cmake - the Ada-only GGUF-quantized Muse Glimmer model.
add_library(museglimmer_gguf_kernels STATIC src/models/museglimmer_gguf/kernels/attn.cu
  src/models/museglimmer_gguf/kernels/attn_mma.cu src/models/museglimmer_gguf/kernels/attn_prompt.cu
  src/models/museglimmer_gguf/kernels/glue.cu)
target_include_directories(museglimmer_gguf_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(museglimmer_gguf_kernels PUBLIC core ${_gpu_runtime_target})

add_library(model_museglimmer_gguf STATIC src/models/museglimmer_gguf/adapter.cpp
  src/models/museglimmer_gguf/pack.cpp src/models/museglimmer_gguf/model.cpp
  src/models/museglimmer_gguf/session.cpp src/models/museglimmer_gguf/products.cpp)
target_include_directories(model_museglimmer_gguf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_museglimmer_gguf PUBLIC model tokenizer engine_session grammar
  museglimmer_gguf_kernels kernels mmq session_core core ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(museglimmer_gguf_smoke_test tests/models/museglimmer_gguf/smoke_test.cpp)
  target_include_directories(museglimmer_gguf_smoke_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(museglimmer_gguf_smoke_test PRIVATE model_museglimmer_gguf ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_gguf_smoke COMMAND museglimmer_gguf_smoke_test)
  set_tests_properties(museglimmer_gguf_smoke PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(museglimmer_gguf_rope_parity_test tests/models/museglimmer_gguf/rope_parity.cpp)
  target_include_directories(museglimmer_gguf_rope_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(museglimmer_gguf_rope_parity_test PRIVATE museglimmer_gguf_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_gguf_rope_parity COMMAND museglimmer_gguf_rope_parity_test)
  set_tests_properties(museglimmer_gguf_rope_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
