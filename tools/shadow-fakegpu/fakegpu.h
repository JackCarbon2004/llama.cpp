#pragma once

// A fake GPU for tests on machines without CUDA (fakegpu.cpp). With LLAMA_FAKEGPU=1 in the environment, registers a ggml
// backend "CUDA" with one device "CUDA0" whose streams, asynchronous copies and events are emulated on the CPU, and
// returns true. Call it before any model is loaded. Does nothing (returns false) without the variable or when a real GPU
// backend is present.
bool llama_fakegpu_register();
