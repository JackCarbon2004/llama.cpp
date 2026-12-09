# Shadow-MoE fork of llama.cpp (drop 2)

- **Upstream:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at `239242322dc24e8c15a458b1beae5064e3358cf8` (2026-11-23, "ggml: compact bias on the existing FLASH_ATTN_EXT (#32740)").
- **On top:** the 23 Shadow-MoE patches, applied in this order (34 commits: 0004 and 0006 are multi-commit mail series):

  1. `0001-moe-cache-physical-keys.patch`
  2. `0002-moe-cache-prefetch.patch`
  3. `0004-live-shadow.patch`
  4. `0006-gptoss-shadow.patch`
  5. `0020-gptoss-moe-clock.patch`
  6. `0022-gptoss-prefetch-budget.patch`
  7. `0023-gptoss-prefetch-inflight.patch`
  8. `0024-gptoss-live-defaults.patch`
  9. `0025-gptoss-device-biases.patch`
  10. `0026-gptoss-inkling-taps-heads.patch`
  11. `0027-gptoss-anchor-mlp-heads.patch`
  12. `0028-gptoss-kv-borrow.patch`
  13. `0029-fakegpu-test-rig.patch`
  14. `0030-moe-cache-pump.patch`
  15. `0031-kvb-norm-fold.patch`
  16. `0032-rope-yarn-truncate.patch`
  17. `0033-gptoss-shadow-pad-quant.patch`
  18. `0034-shadow-cpu-experts.patch`
  19. `0035-shadow-cpu-runner.patch`
  20. `0036-shadow-prepump.patch`
  21. `0037-shadow-cpu-memory.patch`
  22. `0038-shadow-cpu-prefill-read.patch`
  23. `0039-shadow-cpu-prefill-async.patch`

- The same patches as files: `patches/` in the [Shadow-MoE repo](https://github.com/JackCarbon2004/Shadow-MoE). Applying them in order to the upstream commit gives this tree, file for file.
- **Build:** `cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-completion llama-shadow-tf`
- **The CPU runner (drop 2):** `LLAMA_SHADOW_CPU=1` evaluates the shadow on 2-4 host threads with 2 MiB of VRAM (0035-0038); its prompt pass runs in the background, so the target does not wait for it (0039); the expert cache keeps the VRAM the shadow no longer uses.
- **Where the shadow runs:** `llama-completion` and `llama-shadow-tf` only. `llama-server` and `llama-cli` load it but never forecast ahead (see the Shadow-MoE README, "Limits").
- **License:** llama.cpp is MIT; the Shadow-MoE patches are MIT too.
