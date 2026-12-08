# Strata (Qwen4-35B-A3B DFlash2 + PEFT LoRA fork)

Fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.26`) with three additions for single-GPU Qwen4-35B-A3B (`UD-IQ4_XS`):

1. **DFlash2 `N=2048` + `block_input` taps:** removes hardcoded `2560` / `80` strides in `dflash2.hpp`/`dflash2.cpp` and taps `mixed_` (`block_input`) at layers `20, 24, 28, 32, 36` to match `RadixArk/Qwen4-35B-A3B-Dflash2`, plus a Pascal (`< sm_70`) `__shfl_sync` fallback for `__match_any_sync` in `verify_kernels.cu`.
2. **Zero-eviction elastic KV (`kvg_ensure`):** allocates elastic KV chunks from free VRAM before evicting resident experts.
3. **Single-pass PEFT `--lora PATH[:SCALE]`:** loads standard Hugging Face PEFT LoRA adapters (`adapter_model.safetensors` + `adapter_config.json`) on pass 0 across all layers (`linear_attn.*`, `self_attn.*`, `mlp.gate`, `mlp.shared_expert.*`) using Strata's CUDA LoRA kernels with zero extra loop passes.

## Measured numbers (Unsloth `UD-IQ4_XS` + RadixArk DFlash2 Q4)

| Hardware | Config | Code Decode | Prose Decode | Cold Prefill | Notes |
|---|---|---:|---:|---:|---|
| 1× RTX 3090 24 GB (`sm_86`, 297 W, +140/+1600 NVML) | Base + DFlash2 Q4 | 371–392 tok/s | 238–263 tok/s | 5,068 tok/s (14K) | 10,240/10,240 experts resident, 0 evictions |
| 1× RTX 3090 24 GB (`sm_86`, 297 W) | + `--lora` (`UnderTides/Qwen4-35B-A3B-Heretic-LoRA`, 80 hooks, r=3) | 350.2 tok/s | 335.9 tok/s (multi-turn) | — | 72.5% DFlash2 acceptance, +16 MiB VRAM |
| 1× RTX 3090 24 GB (`sm_86`, 297 W) | + `--loop-adapter` (`T=2`, `Qwen4-35B-A3B-Loop.safetensors`) + DFlash2 Q4 | 220–321 tok/s | — | 3,400 tok/s (14K) | 8/10 vs 6/10 on 10-problem executable coding eval (`low`) |
| 1× GTX 1080 8 GB (`sm_61`) + 23 GiB RAM | `--ple-io direct --expert-cache 2050` + DFlash2 Q4 | 48.2 tok/s (peak 51.2) | 36.4 tok/s | 548 tok/s (4K) | 2,015 experts in VRAM + 13.35 GiB pinned RAM |

## Build (Linux CUDA `sm_86`)

```bash
cmake -S engine -B build-q4 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-q4 --target strata -j
```

## Example `--lora` usage

```bash
./build-q4/strata --serve \
  --pack /path/to/pack-trunk40 \
  --native /path/to/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf \
  --ple-gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --ple-io ram --kv int8 --kv-grow --max-context 262144 \
  --draft dflash2 --draft-model /path/to/qwen4-dflash2-q4.pack --draft-fallback none \
  --mtp-draft-vocab /path/to/draft_vocab.bin --spec 8 --draft-cap 8 --draft-conf 0.45 \
  --lora /path/to/heretic-lora
```

## PEFT `--lora` fix (2026-12-08)

Single-pass PEFT `--lora` adapters loaded with `num_passes = 1` were bypassed in `--serve` mode and used the wrong output stride on `kGdnQkv` in prefill.

Root causes:

- `Prefill::set_loop_request` (`engine/src/prefill/prefill.cpp`) and `Verifier::set_loop_request` (`engine/src/core/verify.cpp`) treated `la.loaded() && passes == 1` as a loop bypass. Because `--serve` calls `set_loop_request` with `req_loop_passes = 1` on every request for single-pass PEFT adapters, all LoRA hooks were skipped in both prefill and decode/verify.
- In `Prefill::run_impl` (`engine/src/prefill/prefill.cpp`), a local chunk-size variable `C` shadowed the file-scope `ssm_conv_channels` constant (`8192`). Passing `(int) C` as `y_ld` to `loop_lora_add` for `kGdnQkv` caused cuBLAS `SGEMM` parameter-13 errors when `C < 8192` and wrong output strides when `C >= 8192` or on the custom kernel path (`T < 8`).

Fixes:

- Exempt `la.peft_lora` from the `passes == 1` loop bypass in `Prefill::set_loop_request` and `Verifier::set_loop_request`.
- Pass `(int) g.ssm_conv_channels` as `y_ld` for `kGdnQkv` in `Prefill::run_impl`.
- Keep batched GDN/QSA commit active for single-pass `peft_lora` in `Verifier::capture_commit`, decline `Prefill::run_multi` when an adapter is loaded (since `lm_run` has no LoRA hooks), and skip allocating unused multi-pass residual and LoopCD scratch buffers for `peft_lora`.
- Give `LoopAdapterStore` a dedicated `sh_blas` cuBLAS handle for the concurrent shared-expert stream (`sh_cs_`) and support `peft_lora` in `loop_adapter_replicate` for multi-GPU layer splits.
- Add `gdn_ab_raw_multi` (matching `gdn_ab_multi` FMA and reduction order) and use `__expf` in `gdn_ab_epilogue_kernel` so `--lora PATH:0.0` is bit-identical to running without `--lora`.
