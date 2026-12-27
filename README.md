# reg-y

Single-header CUDA **Reg-Y** `HFMA2` tile micro-kernel for GP100 (`sm_60`) and other SIMT FP16x2 GPUs without Tensor Cores.

Instead of staging both `W` and `Y` in shared memory, `reg-y` keeps `Y` entirely in registers across warp lanes and broadcasts pairs via `__shfl_sync` + PTX `fma.rn.f16x2` (`.H0_H0` / `.H1_H1` modifiers), while streaming only `W` through a conflict-free double-buffered SMEM tile (`sW[2][BK][BM + 8]`). Periodic FP16 -> FP32 flushes prevent long-K accumulation drift.

## Usage

```cuda
#include "reg_y.cuh"

// 1. Standalone FP16 -> FP32 GEMM: D[N, M] = W[M, K] * Y[N, K]^T
reg_y::gemm_f16(dW, dY, dD, M, N, K, /*ldw=*/K, /*ldy=*/K, /*ldc=*/M, /*num_sms=*/56, stream);

// 2. Custom quantized GEMM (plug in your own dequantizer into sW, e.g. no-fp4 / no-fp8 / no-int):
reg_y::pack_pair_k8(yr0, yr1, y_reg);
reg_y::mma_k_tile<32, 4, 8, 8, 72>(sW[st], tm_base, ln, y_reg, h_acc);
reg_y::flush_f32<4>(h_acc, f_acc, col_scales);
```

## API (`include/reg_y.cuh`)

| Function | Description |
| :--- | :--- |
| `reg_y::hfma2_h0h1(c0, c1, w_m2, y_n2)` | Dual PTX `fma.rn.f16x2` using `.H0_H0` and `.H1_H1` broadcast modifiers |
| `reg_y::pack_pair_k8(y0, y1, out[8])` | Interleaves two `uint4` (`8x fp16`) columns into `8x half2` pairs via `__byte_perm` |
| `reg_y::mma_k_tile<BK, TN, PAIRS, K_PER_LANE, SW_STRIDE>(...)` | Core `8xTN` warp-shuffle Reg-Y `HFMA2` tile loop over staged `sW` (`1-way LDS.128`) |
| `reg_y::flush_f32<TN>(h_acc, f_acc, scales)` | Periodic FP16x2 -> FP32 accumulation flush with per-column scale |
| `reg_y::flush_f32_unscaled<TN>(h_acc, f_acc)` | Periodic FP16x2 -> FP32 accumulation flush (unit scale) |
| `reg_y::gemm_f16(...)` | Ready-to-run `64x64` (`BK=32`, `K_FLUSH=256`, Stream-K / 2D) `F16 -> F32` GEMM |

## Benchmarks (Tesla P100-PCIE-16GB, `sm_60`, 56 SMs)

Compiled with `nvcc -O3 -arch=sm_60 -Iinclude bench/bench_reg_y.cu -o bench_reg_y` (`REG: 112-120`, **`STACK: 0`**, **`LOCAL: 0`**, `9216 B` SMEM, `1024` `HFMA2 .H0_H0/.H1_H1` SASS ops):

| Shape (`M x N x K`) | Time | Throughput | NMSE vs FP64 |
| :--- | ---: | ---: | ---: |
| `4096 x 64 x 4096` | 211.3 us | **10.16 TFLOP/s** | `5.27e-6` |
| `4096 x 128 x 4096` | 360.6 us | **11.91 TFLOP/s** | `5.52e-6` |
| `6656 x 64 x 6656` | 472.1 us | **12.01 TFLOP/s** | `5.56e-6` |
| `9984 x 128 x 6656` | 1347.1 us | **12.63 TFLOP/s** | `6.04e-6` |
| `4096 x 512 x 4096` | 1316.1 us | **13.05 TFLOP/s** | `5.51e-6` |

## License

MIT -- see [LICENSE](LICENSE).
