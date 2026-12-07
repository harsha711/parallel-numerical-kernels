/* HW3 Task 2: CSR SpMV on the GPU, one WARP per row.
 *
 * REQUIRED, alongside spmv-cuda-scalar.cu and spmv-cuda-ell.cu.
 * Read include/spmv_cuda.h first.
 *
 * The point of this kernel: the 32 lanes of a warp walk one row together, so
 * consecutive lanes read consecutive vals/col_idx and the loads coalesce, and
 * a long row is shared by 32 threads instead of stalling one. The cost is a
 * cross-lane reduction per row, and 32 threads idling on a row with fewer than
 * 32 nonzeros. Which effect wins depends on the matrix -- analyze this in the
 * GPU behavior report.
 *
 * Build and test:
 *   make spmv_cuda_vector
 *   ./spmv_cuda_vector matrices/pkustk14.mtx --block=256
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "spmv_cuda.h"

#define WARP_SIZE 32

#define CUDA_TRY(call)                                                        \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__,            \
                    #call, cudaGetErrorString(_e));                           \
            return 1;                                                         \
        }                                                                     \
    } while (0)

typedef struct spmv_ctx
{
    int num_rows, num_cols, num_nonzeros;
    int   * d_row_ptr;
    int   * d_col_idx;
    float * d_vals;
    float * d_x;
    float * d_y;
    cuda_stats stats;
} spmv_ctx;


/* TODO (Task 2): one warp per row.
 *
 *   warp = (blockIdx.x*blockDim.x + threadIdx.x) / WARP_SIZE   -> the row
 *   lane = threadIdx.x % WARP_SIZE                             -> 0..31
 *
 * Each lane sums vals[k]*x[col_idx[k]] for k = row_ptr[row]+lane,
 * stepping by WARP_SIZE to row_ptr[row+1]. Then reduce the 32 partial sums
 * with __shfl_down_sync (offsets 16, 8, 4, 2, 1) and have lane 0 write y[row].
 *
 * Two things to get right: guard row < num_rows, and remember blockDim.x must
 * be a multiple of WARP_SIZE for the lane arithmetic to hold -- the harness
 * already rejects a --block that is not.
 *
 * The reduction sums each row in a different order than the sequential
 * baseline, so a small nonzero relative error is expected. That is rounding. */
__global__ void spmv_csr_vector_kernel(int num_rows,
                                       const int * __restrict__ row_ptr,
                                       const int * __restrict__ col_idx,
                                       const float * __restrict__ vals,
                                       const float * __restrict__ x,
                                       float * __restrict__ y)
{
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int row  = tid / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    /* The guard is per warp (row is the same for all 32 lanes), so a whole
     * warp either returns or stays -- the full-mask shuffle below is safe. */
    if (row >= num_rows) return;

    int start = row_ptr[row];
    int end   = row_ptr[row+1];

    /* consecutive lanes read consecutive vals/col_idx: coalesced */
    float sum = 0.0f;
    for (int k = start + lane; k < end; k += WARP_SIZE)
        sum += vals[k] * x[col_idx[k]];

    /* tree reduction across the warp; lane 0 ends up with the row total */
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane == 0)
        y[row] = sum;
}


extern "C" int spmv_cuda_setup(const csr_matrix * A, const cuda_opts * opts,
                               void ** ctx)
{
    spmv_ctx * c = (spmv_ctx*)calloc(1, sizeof(spmv_ctx));
    if (!c) return 1;

    c->num_rows     = A->num_rows;
    c->num_cols     = A->num_cols;
    c->num_nonzeros = A->num_nonzeros;

    *ctx = c;   /* so teardown can free whatever was allocated if a call fails */
    CUDA_TRY(cudaMalloc((void**)&c->d_row_ptr, (size_t)(c->num_rows + 1) * sizeof(int)));
    CUDA_TRY(cudaMalloc((void**)&c->d_col_idx, (size_t)c->num_nonzeros * sizeof(int)));
    CUDA_TRY(cudaMalloc((void**)&c->d_vals,    (size_t)c->num_nonzeros * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**)&c->d_x,       (size_t)c->num_cols * sizeof(float)));
    CUDA_TRY(cudaMalloc((void**)&c->d_y,       (size_t)c->num_rows * sizeof(float)));

    CUDA_TRY(cudaMemcpy(c->d_row_ptr, A->row_ptr, (size_t)(c->num_rows + 1) * sizeof(int),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(c->d_col_idx, A->col_idx, (size_t)c->num_nonzeros * sizeof(int),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(c->d_vals,    A->vals,    (size_t)c->num_nonzeros * sizeof(float),
                        cudaMemcpyHostToDevice));

    /* TODO: the launch configuration. Careful -- you now need one WARP per row,
     * not one thread, so the grid covers num_rows*WARP_SIZE threads. Getting
     * this wrong is the classic way to silently compute only the first
     * 1/32 of y. */
    int warps_per_block = opts->block_size / WARP_SIZE;
    c->stats.block_size      = opts->block_size;
    c->stats.grid_size       = (c->num_rows + warps_per_block - 1) / warps_per_block;
    c->stats.threads_per_row = WARP_SIZE;

    *ctx = c;
    return 0;
}


/* Same check for the void functions: report and exit, since there is no
 * return code to hand back to the harness. */
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__,            \
                    #call, cudaGetErrorString(_e));                           \
            exit(1);                                                          \
        }                                                                     \
    } while (0)


extern "C" void spmv_cuda_h2d(void * ctx, const float * x)
{
    spmv_ctx * c = (spmv_ctx*)ctx;
    CUDA_CHECK(cudaMemcpy(c->d_x, x, (size_t)c->num_cols * sizeof(float),
                          cudaMemcpyHostToDevice));
}


extern "C" void spmv_cuda_kernel(void * ctx)
{
    spmv_ctx * c = (spmv_ctx*)ctx;
    spmv_csr_vector_kernel<<<c->stats.grid_size, c->stats.block_size>>>(
        c->num_rows, c->d_row_ptr, c->d_col_idx, c->d_vals, c->d_x, c->d_y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}


extern "C" void spmv_cuda_d2h(void * ctx, float * y)
{
    spmv_ctx * c = (spmv_ctx*)ctx;
    CUDA_CHECK(cudaMemcpy(y, c->d_y, (size_t)c->num_rows * sizeof(float),
                          cudaMemcpyDeviceToHost));
}


extern "C" void spmv_cuda_stats(void * ctx, cuda_stats * out)
{
    spmv_ctx * c = (spmv_ctx*)ctx;
    *out = c->stats;
}


extern "C" void spmv_cuda_teardown(void * ctx)
{
    spmv_ctx * c = (spmv_ctx*)ctx;
    if (!c) return;
    cudaFree(c->d_row_ptr);
    cudaFree(c->d_col_idx);
    cudaFree(c->d_vals);
    cudaFree(c->d_x);
    cudaFree(c->d_y);
    free(c);
}
