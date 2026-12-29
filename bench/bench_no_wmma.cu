#include "no_wmma.cuh"
#include "no_wmma_loaders.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check_cuda(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename OutT>
static double check_nmse_f16(
        const std::vector<half> & hW,
        const std::vector<half> & hY,
        const std::vector<OutT> & hD,
        int M, int N, int K,
        double & max_err) {
    max_err = 0.0;
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    const int step_m = (M > 64) ? (M / 32) : 1;
    const int step_n = (N > 32) ? (N / 16) : 1;
    for (int n = 0; n < N; n += step_n) {
        for (int m = 0; m < M; m += step_m) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += (double) __half2float(hW[(size_t) m * K + k])
                     * (double) __half2float(hY[(size_t) n * K + k]);
            }
            const double got = std::is_same<OutT, half>::value
                ? (double) __half2float(hD[(size_t) n * M + m])
                : (double) hD[(size_t) n * M + m];
            const double diff = std::fabs(got - ref);
            if (diff > max_err) max_err = diff;
            sum_sq_err += diff * diff;
            sum_sq_ref += ref * ref;
        }
    }
    return (sum_sq_ref > 0.0) ? (sum_sq_err / sum_sq_ref) : 0.0;
}

template <typename Fn>
static double bench_us(Fn fn, int warm = 10, int iters = 40) {
    for (int i = 0; i < warm; ++i) fn();
    check_cuda(cudaDeviceSynchronize(), "warmup sync");
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(ev1);
    check_cuda(cudaEventSynchronize(ev1), "bench sync");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return (ms * 1e3) / iters;
}

static void run_case(int M, int N, int K, int num_sms) {
    std::vector<half>  hW((size_t) M * K);
    std::vector<half>  hY((size_t) N * K);
    std::vector<float> hDf((size_t) N * M, 0.0f);
    std::vector<half>  hDh((size_t) N * M);

    std::srand(42);
    for (auto & v : hW) v = __float2half(((float) std::rand() / RAND_MAX - 0.5f) * 0.25f);
    for (auto & v : hY) v = __float2half(((float) std::rand() / RAND_MAX - 0.5f) * 0.25f);

    half  * dW  = nullptr;
    half  * dY  = nullptr;
    float * dDf = nullptr;
    half  * dDh = nullptr;
    check_cuda(cudaMalloc(&dW,  hW.size()  * sizeof(half)),  "malloc W");
    check_cuda(cudaMalloc(&dY,  hY.size()  * sizeof(half)),  "malloc Y");
    check_cuda(cudaMalloc(&dDf, hDf.size() * sizeof(float)), "malloc Df");
    check_cuda(cudaMalloc(&dDh, hDh.size() * sizeof(half)),  "malloc Dh");
    check_cuda(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D W");
    check_cuda(cudaMemcpy(dY, hY.data(), hY.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D Y");

    check_cuda(no_wmma::gemm_f16(dW, dY, dDf, M, N, K, K, K, M, num_sms), "f32 warmup");
    check_cuda(no_wmma::gemm_f16_to_f16(dW, dY, dDh, M, N, K, K, K, M, num_sms), "f16 warmup");
    check_cuda(cudaDeviceSynchronize(), "sync");
    check_cuda(cudaMemcpy(hDf.data(), dDf, hDf.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H Df");
    check_cuda(cudaMemcpy(hDh.data(), dDh, hDh.size() * sizeof(half),  cudaMemcpyDeviceToHost), "D2H Dh");

    double err_f = 0.0, err_h = 0.0;
    const double nmse_f = check_nmse_f16(hW, hY, hDf, M, N, K, err_f);
    const double nmse_h = check_nmse_f16(hW, hY, hDh, M, N, K, err_h);

    const double us_f = bench_us([&]() {
        check_cuda(no_wmma::gemm_f16(dW, dY, dDf, M, N, K, K, K, M, num_sms), "gemm f32");
    });
    const double us_h = bench_us([&]() {
        check_cuda(no_wmma::gemm_f16_to_f16(dW, dY, dDh, M, N, K, K, K, M, num_sms), "gemm f16");
    });

    const double flops = 2.0 * (double) M * (double) N * (double) K;
    const double tf_f  = flops / (us_f * 1e6);
    const double tf_h  = flops / (us_h * 1e6);

    std::printf("M=%5d N=%4d K=%5d | F32: %7.1f us (%5.2f TF, nmse=%.1e) | F16: %7.1f us (%5.2f TF, nmse=%.1e)\n",
                M, N, K, us_f, tf_f, nmse_f, us_h, tf_h, nmse_h);

    cudaFree(dW);
    cudaFree(dY);
    cudaFree(dDf);
    cudaFree(dDh);
}

#if defined(NO_WMMA_HAS_NO_FP8)
static void run_fp8_case(int M, int N, int K, int num_sms) {
    std::vector<uint8_t> hW((size_t) M * K);
    std::vector<float>   hS((size_t) M, 0.25f);
    std::vector<half>    hY((size_t) N * K);
    std::srand(42);
    for (auto & v : hW) v = (uint8_t) (0x38 + (std::rand() & 7));
    for (auto & v : hY) v = __float2half(((float) std::rand() / RAND_MAX - 0.5f) * 0.25f);

    uint8_t * dW = nullptr;
    float   * dS = nullptr;
    half    * dY = nullptr;
    half    * dD = nullptr;
    check_cuda(cudaMalloc(&dW, hW.size()), "malloc W8");
    check_cuda(cudaMalloc(&dS, hS.size() * sizeof(float)), "malloc S");
    check_cuda(cudaMalloc(&dY, hY.size() * sizeof(half)), "malloc Y");
    check_cuda(cudaMalloc(&dD, (size_t) N * M * sizeof(half)), "malloc D");
    check_cuda(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice), "H2D W8");
    check_cuda(cudaMemcpy(dS, hS.data(), hS.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D S");
    check_cuda(cudaMemcpy(dY, hY.data(), hY.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D Y");

    no_wmma::Fp8RowWLoader::Params wp{ dW, dS, K };
    const double us = bench_us([&]() {
        check_cuda(no_wmma::gemm<no_wmma::Fp8RowWLoader, 256, half>(wp, dY, dD, M, N, K, K, M, num_sms), "fp8 gemm");
    });
    const double tf = (2.0 * (double) M * (double) N * (double) K) / (us * 1e6);
    std::printf("FP8  M=%5d N=%4d K=%5d | F16: %7.1f us (%5.2f TF)\n", M, N, K, us, tf);

    cudaFree(dW);
    cudaFree(dS);
    cudaFree(dY);
    cudaFree(dD);
}
#endif

int main() {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "get props");
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const int sms = prop.multiProcessorCount;
    run_case(4096,    1, 4096, sms);
    run_case(4096,    4, 4096, sms);
    run_case(4096,    8, 4096, sms);
    run_case(4096,   16, 4096, sms);
    run_case(4096,   32, 4096, sms);
    run_case(4096,   64, 4096, sms);
    run_case(4096,  128, 4096, sms);
    run_case(4096,  256, 4096, sms);
    run_case(4096,  512, 4096, sms);
    run_case(4096, 1024, 4096, sms);
    run_case(4096, 2048, 4096, sms);
    run_case(6656,   64, 6656, sms);
    run_case(9984,  128, 6656, sms);

#if defined(NO_WMMA_HAS_NO_FP8)
    run_fp8_case(4096,    8, 4096, sms);
    run_fp8_case(4096,  256, 4096, sms);
    run_fp8_case(4096, 1024, 4096, sms);
    run_fp8_case(4096, 2048, 4096, sms);
#endif
    return 0;
}
