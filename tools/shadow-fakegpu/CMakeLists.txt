# tests only: a stand-in GPU device (LLAMA_FAKEGPU=1), linked into the shadow tools
add_library(llama-fakegpu STATIC fakegpu.cpp)
target_include_directories(llama-fakegpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(llama-fakegpu PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/ggml/include)
target_link_libraries(llama-fakegpu PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(llama-fakegpu PRIVATE cxx_std_17)
set_target_properties(llama-fakegpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
