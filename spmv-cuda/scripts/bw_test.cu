/* Device memory bandwidth, for the roofline ceiling.
 *
 * Theoretical peak from the memory clock and bus width, plus a measured
 * STREAM-style read, copy and triad over arrays far larger than L2, so the number is DRAM, not
 * cache. Prints CSV:
 *
 *   test,bytes_per_iter,ms,gbytes
 *
 *   nvcc -O3 -arch=sm_89 -o scripts/bw_test scripts/bw_test.cu
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) {          \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e));   \
    exit(1); } } while (0)

__global__ void k_read(const float * __restrict__ a, float * out, size_t n)
{
    float s = 0.0f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        s += a[i];
    if (s == 12345.678f) *out = s;   /* never true; keeps the loads alive */
}

__global__ void k_copy(const float * __restrict__ a, float * __restrict__ b, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        b[i] = a[i];
}

__global__ void k_triad(const float * __restrict__ a, const float * __restrict__ b,
                        float * __restrict__ c, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        c[i] = a[i] + 3.0f * b[i];
}

int main(void)
{
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int mem_khz = 0, bus_bits = 0, l2 = 0;
    CK(cudaDeviceGetAttribute(&mem_khz,  cudaDevAttrMemoryClockRate, 0));
    CK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    CK(cudaDeviceGetAttribute(&l2,       cudaDevAttrL2CacheSize, 0));
    double peak = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;   /* DDR */
    fprintf(stderr, "%s: %d SMs, L2 %.1f MB, bus %d bit, mem clock %.0f MHz\n",
            p.name, p.multiProcessorCount, l2 / 1048576.0, bus_bits, mem_khz / 1e3);

    const size_t n = (size_t)256 << 20;          /* 256M floats = 1 GiB per array */
    float *a, *b, *c, *out;
    CK(cudaMalloc(&a, n * sizeof(float)));
    CK(cudaMalloc(&b, n * sizeof(float)));
    CK(cudaMalloc(&c, n * sizeof(float)));
    CK(cudaMalloc(&out, sizeof(float)));
    CK(cudaMemset(a, 0, n * sizeof(float)));
    CK(cudaMemset(b, 0, n * sizeof(float)));

    int grid = p.multiProcessorCount * 8, block = 256;
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));

    printf("test,bytes_per_iter,ms,gbytes\n");
    printf("theoretical_peak,0,0,%.1f\n", peak);

    const int reps = 20;
    for (int test = 0; test < 3; test++) {
        size_t bytes = (test == 0 ? 1 : test == 1 ? 2 : 3) * n * sizeof(float);
        float best = 1e30f;
        for (int r = 0; r < reps + 1; r++) {
            CK(cudaEventRecord(t0));
            if (test == 0) k_read <<<grid, block>>>(a, out, n);
            if (test == 1) k_copy <<<grid, block>>>(a, b, n);
            if (test == 2) k_triad<<<grid, block>>>(a, b, c, n);
            CK(cudaEventRecord(t1));
            CK(cudaEventSynchronize(t1));
            CK(cudaGetLastError());
            float ms; CK(cudaEventElapsedTime(&ms, t0, t1));
            if (r > 0 && ms < best) best = ms;      /* r == 0 is warm-up */
        }
        const char * name = test == 0 ? "read" : test == 1 ? "copy" : "triad";
        printf("%s,%zu,%.4f,%.1f\n", name, bytes, best, bytes / (best * 1e-3) / 1e9);
    }

    cudaFree(a); cudaFree(b); cudaFree(c); cudaFree(out);
    return 0;
}
