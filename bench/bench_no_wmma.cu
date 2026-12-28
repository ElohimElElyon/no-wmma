#include "no_wmma.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check_cuda(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

static void run_case(int M, int N, int K, int num_sms) {
    std::vector<half>  hW((size_t) M * K);
    std::vector<half>  hY((size_t) N * K);
    std::vector<float> hD((size_t) N * M, 0.0f);

    std::srand(42);
    for (auto & v : hW) v = __float2half(((float) std::rand() / RAND_MAX - 0.5f) * 0.25f);
    for (auto & v : hY) v = __float2half(((float) std::rand() / RAND_MAX - 0.5f) * 0.25f);

    half  * dW = nullptr;
    half  * dY = nullptr;
    float * dD = nullptr;
    check_cuda(cudaMalloc(&dW, hW.size() * sizeof(half)), "malloc W");
    check_cuda(cudaMalloc(&dY, hY.size() * sizeof(half)), "malloc Y");
    check_cuda(cudaMalloc(&dD, hD.size() * sizeof(float)), "malloc D");
    check_cuda(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D W");
    check_cuda(cudaMemcpy(dY, hY.data(), hY.size() * sizeof(half), cudaMemcpyHostToDevice), "H2D Y");

    // Warmup + correctness check on sampled entries
    check_cuda(no_wmma::gemm_f16(dW, dY, dD, M, N, K, K, K, M, num_sms), "gemm warmup");
    check_cuda(cudaDeviceSynchronize(), "sync");
    check_cuda(cudaMemcpy(hD.data(), dD, hD.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H D");

    double max_err = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    const int step_m = (M > 64) ? (M / 32) : 1;
    const int step_n = (N > 32) ? (N / 16) : 1;
    for (int n = 0; n < N; n += step_n) {
        for (int m = 0; m < M; m += step_m) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += (double) __half2float(hW[(size_t) m * K + k])
                     * (double) __half2float(hY[(size_t) n * K + k]);
            }
            const double got = (double) hD[(size_t) n * M + m];
            const double diff = std::fabs(got - ref);
            if (diff > max_err) max_err = diff;
            sum_sq_err += diff * diff;
            sum_sq_ref += ref * ref;
        }
    }
    const double nmse = (sum_sq_ref > 0.0) ? (sum_sq_err / sum_sq_ref) : 0.0;

    // Benchmark
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    const int iters = 40;
    cudaEventRecord(ev0);
    for (int i = 0; i < iters; ++i) {
        check_cuda(no_wmma::gemm_f16(dW, dY, dD, M, N, K, K, K, M, num_sms), "gemm bench");
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    const double us = (ms * 1e3) / iters;
    const double tflops = (2.0 * (double) M * (double) N * (double) K) / (us * 1e6);

    std::printf("M=%5d N=%4d K=%5d | %7.1f us | %6.2f TFLOP/s | max_err=%.2e nmse=%.2e\n",
                M, N, K, us, tflops, max_err, nmse);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(dW);
    cudaFree(dY);
    cudaFree(dD);
}

int main() {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "get props");
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    run_case(4096,   1, 4096, prop.multiProcessorCount);
    run_case(4096,   4, 4096, prop.multiProcessorCount);
    run_case(4096,   8, 4096, prop.multiProcessorCount);
    run_case(4096,  16, 4096, prop.multiProcessorCount);
    run_case(4096,  32, 4096, prop.multiProcessorCount);
    run_case(4096,  64, 4096, prop.multiProcessorCount);
    run_case(4096, 128, 4096, prop.multiProcessorCount);
    run_case(6656,  64, 6656, prop.multiProcessorCount);
    run_case(9984, 128, 6656, prop.multiProcessorCount);
    run_case(4096, 512, 4096, prop.multiProcessorCount);
    return 0;
}
