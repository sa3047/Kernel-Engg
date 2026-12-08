// Kernel 3: 32 x 32 chunks of A and B in shared memory; one element of C for each thread (Lecture 7).
// Launch (fixed by a2.py): grid (N/32, M/32), block (32, 32). M, N and K are multiples of 32.
// Before you write it: Problem 1(c).
extern "C" __global__ void __launch_bounds__(1024) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    // threadIdx.x: 0..31
    // threadIdx.y: 0..31
    // blockIdx.x: 0..(N/32 - 1)
    // blockIdx.y: 0..(M/32 - 1)
    // where in the output matrix C we are calculating!
    const int row = blockIdx.y * 32 + ty;
    const int col = blockIdx.x * 32 + tx;

    float sum = 0.0f;
    for (int bk = 0; bk < K; bk += 32) {
        // bk = 0, 32, 64 ...
        // each thread reads one element of A and B to contribute to the sum
        // thread (tx,ty) reads A[row, bk + tx] and B[bk + ty, col]
        As[ty][tx] = A[row * K + (bk + tx)];
        Bs[ty][tx] = B[(bk + ty) * N + col];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    C[row * N + col] = sum;
}
