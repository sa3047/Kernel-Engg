// Kernel 6: kernel 5 with 16-byte moves (Lecture 9): float4 loads from global memory, A's chunk stored in shared
// memory turned on its side so that a thread's TM values of A sit side by side, and float4 reads from shared memory.
// Sizes: -DBM -DBN -DBK -DTM -DTN; a2.py only sends sizes where TM, TN, BK, BM and BN are multiples of 4.
// Launch (fixed by a2.py): grid (N/BN, M/BM), block ((BM/TM) * (BN/TN)).
// Before you write it: Problem 4.
#define NT ((BM / TM) * (BN / TN))
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    // -------------------------------------------------------------------------
    // Shared memory tiles (aligned to 16 bytes for float4 LDS.128 / STS.128):
    //   As[BK][BM]: A's BM x BK chunk stored TRANSPOSED (turned on its side)
    //               so element A_chunk[m][k] lives at As[k][m] (word k*BM + m).
    //               At inner step k, a thread's TM values As[k][row_base .. row_base+TM-1]
    //               sit contiguously -> fetched via TM/4 float4 LDS.128 instructions.
    //   Bs[BK][BN]: B's BK x BN chunk stored row-major; Bs[k][col_base .. col_base+TN-1]
    //               is already contiguous -> fetched via TN/4 float4 LDS.128 instructions.
    // -------------------------------------------------------------------------
    alignas(16) __shared__ float As[BK][BM];
    alignas(16) __shared__ float Bs[BK][BN];

    // -------------------------------------------------------------------------
    // 1. Grid & Block coordinates (Tab 1: blockIdx)
    //    grid = (N / BN, M / BM) -> blockIdx.x walks columns (N), blockIdx.y walks rows (M)
    //    This block owns C[block_row .. block_row + BM - 1][block_col .. block_col + BN - 1].
    // -------------------------------------------------------------------------
    const int block_row = blockIdx.y * BM;   // first row of A and C this block computes
    const int block_col = blockIdx.x * BN;   // first col of B and C this block computes

    // -------------------------------------------------------------------------
    // 2. 1D Thread -> 2D Patch ownership (Tab 2: threadIdx.x)
    //    Same 2D patch layout as Kernel 5; TM and TN are multiples of 4 so
    //    row_base and col_base are always multiples of 4 (16-byte aligned).
    // -------------------------------------------------------------------------
    const int t = threadIdx.x;               // 0 .. NT - 1
    const int patches_per_row = BN / TN;
    const int thread_row = t / patches_per_row;
    const int thread_col = t % patches_per_row;
    const int row_base = thread_row * TM;    // owns rows row_base .. row_base + TM - 1
    const int col_base = thread_col * TN;    // owns cols col_base .. col_base + TN - 1

    // Register file for this thread (Tab 4):
    //   acc[TM][TN] holds partial sums; regA[TM] and regB[TN] hold one k-step's operands.
    float acc[TM][TN] = {};
    float regA[TM];
    float regB[TN];

    // Number of 4-float (16-byte) vectors across one row of A's chunk and B's chunk
    constexpr int A_VEC_PER_ROW = BK / 4;
    constexpr int B_VEC_PER_ROW = BN / 4;
    constexpr int A_TOTAL_VECS  = (BM * BK) / 4;
    constexpr int B_TOTAL_VECS  = (BK * BN) / 4;

    // Walk along K in chunks of BK (Tab 1 & Tab 5)
    for (int bk = 0; bk < K; bk += BK) {
        // ---------------------------------------------------------------------
        // 3a. Cooperative float4 Load of A + Transpose into As[BK][BM] (Tab 3)
        //     All NT threads act as a 1D copy crew over A_TOTAL_VECS float4 packets.
        //     idx = t, t + NT, ... handles NT <, ==, or > A_TOTAL_VECS cleanly.
        //     Each thread loads 4 consecutive floats from global A via LDG.128,
        //     then scatters them down column a_row of transposed As[BK][BM].
        // ---------------------------------------------------------------------
        for (int idx = t; idx < A_TOTAL_VECS; idx += NT) {
            const int a_row = idx / A_VEC_PER_ROW;         // row inside A chunk (0 .. BM - 1)
            const int a_col = (idx % A_VEC_PER_ROW) * 4;   // col inside A chunk (0, 4, ..., BK - 4)
            const float4 tmp = reinterpret_cast<const float4*>(
                &A[(block_row + a_row) * K + (bk + a_col)])[0];
            As[a_col + 0][a_row] = tmp.x;
            As[a_col + 1][a_row] = tmp.y;
            As[a_col + 2][a_row] = tmp.z;
            As[a_col + 3][a_row] = tmp.w;
        }

        // ---------------------------------------------------------------------
        // 3b. Cooperative float4 Load of B into Bs[BK][BN] (Tab 3)
        //     B is already row-major along N, so each thread does one 16-byte
        //     global load (LDG.128) and one 16-byte shared store (STS.128).
        // ---------------------------------------------------------------------
        for (int idx = t; idx < B_TOTAL_VECS; idx += NT) {
            const int b_row = idx / B_VEC_PER_ROW;         // row inside B chunk (0 .. BK - 1)
            const int b_col = (idx % B_VEC_PER_ROW) * 4;   // col inside B chunk (0, 4, ..., BN - 4)
            reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] =
                reinterpret_cast<const float4*>(
                    &B[(bk + b_row) * N + (block_col + b_col)])[0];
        }

        // Wait until the entire block finishes loading As and Bs before any thread reads them
        __syncthreads();

        // ---------------------------------------------------------------------
        // 4. Inner Loop: 16-Byte SMEM Reads (LDS.128) + Outer Product (Tab 4)
        //    At each step k = 0 .. BK - 1:
        //      - Read TM values from As[k][row_base .. row_base+TM-1] via TM/4 float4 loads
        //      - Read TN values from Bs[k][col_base .. col_base+TN-1] via TN/4 float4 loads
        //      - Compute all TM * TN FMAs purely in registers (0 extra SMEM reads)
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; m += 4) {
                const float4 a_vec = reinterpret_cast<const float4*>(&As[k][row_base + m])[0];
                regA[m + 0] = a_vec.x;
                regA[m + 1] = a_vec.y;
                regA[m + 2] = a_vec.z;
                regA[m + 3] = a_vec.w;
            }
            #pragma unroll
            for (int n = 0; n < TN; n += 4) {
                const float4 b_vec = reinterpret_cast<const float4*>(&Bs[k][col_base + n])[0];
                regB[n + 0] = b_vec.x;
                regB[n + 1] = b_vec.y;
                regB[n + 2] = b_vec.z;
                regB[n + 3] = b_vec.w;
            }
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    acc[m][n] += regA[m] * regB[n];
                }
            }
        }

        // Wait until all threads finish reading As and Bs before the next bk chunk overwrites them
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // 5. Vectorized Write Back to Global C via float4 STG.128 (Tab 5)
    //    For each row m of this thread's patch, pack 4 consecutive accumulators
    //    into a float4 and store 16 bytes at a time into global C (M x N).
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; n += 4) {
            reinterpret_cast<float4*>(
                &C[(block_row + row_base + m) * N + (block_col + col_base + n)])[0] =
                make_float4(acc[m][n + 0], acc[m][n + 1], acc[m][n + 2], acc[m][n + 3]);
        }
    }
}
