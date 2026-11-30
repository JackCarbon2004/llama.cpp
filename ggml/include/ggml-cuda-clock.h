#pragma once

// Timing events for the MoE cache's clock (src/llama-moe-clock.h, LLAMA_MOE_CACHE_CLOCK), kept out of ggml-cuda.h so that
// changing them does not rebuild every CUDA source. Reached through ggml_backend_reg_get_proc_address(reg, name) of the
// CUDA backend registry:
//   "ggml_backend_cuda_event_new_timing" : an event with timing enabled (ggml's own events disable it); recorded with
//                                          ggml_backend_event_record, freed with ggml_backend_event_free
//   "ggml_backend_cuda_event_query"      : 1 if the event's last record has completed, 0 if not yet, -1 on error
//   "ggml_backend_cuda_event_elapsed_ms" : end - start in ms (cudaEventElapsedTime), false unless both have completed

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

typedef ggml_backend_event_t (*ggml_backend_cuda_event_new_timing_t)(ggml_backend_dev_t dev);
typedef int                  (*ggml_backend_cuda_event_query_t)(ggml_backend_event_t event);
typedef bool                 (*ggml_backend_cuda_event_elapsed_ms_t)(ggml_backend_event_t start, ggml_backend_event_t end, float * ms);

#ifdef  __cplusplus
}
#endif
