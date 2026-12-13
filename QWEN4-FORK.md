# Strata (Qwen4-35B-A3B single-3090 fork)

Fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). Branch `qwen4-v0230` carries these patches on `v0.2.30`:

1. **Single-pass PEFT `--lora PATH[:SCALE]`:** loads standard Hugging Face PEFT LoRA adapters (`adapter_model.safetensors` + `adapter_config.json`) on pass 0 across all layers (`linear_attn.*`, `self_attn.*`, `mlp.gate`, `mlp.shared_expert.*`) using Strata's CUDA LoRA kernels with zero extra loop passes, plus a Pascal (`< sm_70`) `__shfl_sync` fallback for `__match_any_sync` in `verify_kernels.cu`.
2. **SM86 INT8 Tensor Core shape gate:** `dense_i8_tc_min_t` defaults to 5, and for windows of at most 16 rows the INT8 TC dense GEMM runs only where it fills the 3090's waves (`n_out >= 4096`, or `n_out >= 2048` with `n_in <= 1024`). `STRATA_DENSE_I8_TC_SHAPE=0` turns the gate off; `STRATA_DENSE_I8_TC_MIN_T` overrides the threshold.
3. **Native BF16 hyper-connection read:** eligible sm_80+ builds use Tensor Cores by default for BF16 weights. `STRATA_HC_BF16TC=0` disables this path. Fused Q8 output requires a counter buffer.
4. **Single-file `--ple-gguf`:** duplicate trunk tensors are skipped when the PLE file is the full single-file GGUF.

Upstream handles the `N=2048` DFlash2 geometry. This fork defaults to `--draft-tap block-input` for RadixArk and uses free VRAM above the GGUF reserve before it evicts experts for elastic K/V.

## Measured numbers (`v0.2.26` fork, Unsloth `UD-IQ4_XS` + RadixArk DFlash2 Q4)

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
