// Kernel 5: 2D tiling (Lecture 9). Each thread owns a TM x TN patch of the BM x BN tile and builds it from outer
// products: TM values of A's chunk and TN values of B's chunk into registers at each step k.
// Sizes: -DBM -DBN -DBK -DTM -DTN. Launch (fixed by a2.py): grid (N/BN, M/BM), block ((BM/TM) * (BN/TN)).
// Before you write it: Problem 3.
#define NT ((BM / TM) * (BN / TN))   // threads in a block = (patch-rows) * (patch-cols)
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    // -------------------------------------------------------------------------
    // 1. Grid & Block coordinates (Tab 1: blockIdx)
    //    grid = (N / BN, M / BM) -> blockIdx.x walks columns (N), blockIdx.y walks rows (M)
    //    This block owns C[block_row .. block_row + BM - 1][block_col .. block_col + BN - 1].
    // -------------------------------------------------------------------------
    const int block_row = blockIdx.y * BM;   // first row of A and C this block computes
    const int block_col = blockIdx.x * BN;   // first col of B and C this block computes

    // -------------------------------------------------------------------------
    // 2. 1D Thread -> 2D Patch ownership (Tab 2: threadIdx.x)
    //    The BM x BN tile is split into (BM / TM) patch-rows by (BN / TN) patch-cols.
    //    Each thread owns a TM x TN patch (generalizing K4 where TN = 1):
    //      patches_per_row = BN / TN                  -> number of patches across one row of the tile
    //      thread_row      = t / patches_per_row      -> which patch-row (0 .. BM/TM - 1)
    //      thread_col      = t % patches_per_row      -> which patch-col (0 .. BN/TN - 1)
    //      row_base        = thread_row * TM          -> owns rows row_base .. row_base + TM - 1
    //      col_base        = thread_col * TN          -> owns cols col_base .. col_base + TN - 1
    // -------------------------------------------------------------------------
    const int t = threadIdx.x;               // 0 .. NT - 1
    const int patches_per_row = BN / TN;
    const int thread_row = t / patches_per_row;
    const int thread_col = t % patches_per_row;
    const int row_base = thread_row * TM;
    const int col_base = thread_col * TN;

    // Register file for this thread (Tab 4):
    //   acc[TM][TN] holds the TM * TN partial sums; regA[TM] and regB[TN] hold one step's operands.
    //   Total register footprint ~ TM*TN + TM + TN floats (e.g., 80 for 8x8; 288 > 255 spills for 16x16).
    float acc[TM][TN] = {};
    float regA[TM];
    float regB[TN];

    // Walk along K in chunks of BK (Tab 1 & Tab 5)
    for (int bk = 0; bk < K; bk += BK) {
        // ---------------------------------------------------------------------
        // 3. Cooperative Load into Shared Memory (Tab 3: As, Bs)
        //    Decoupled from 2D patch ownership: all NT threads act as a flat 1D copy crew.
        //    Strided loop (idx = t; idx < total; idx += NT) handles NT < total (multiple rounds,
        //    e.g. default NT=256 loads 1024 floats in 4 rounds), NT == total, and NT > total.
        //    Adjacent threads get adjacent idx -> consecutive columns -> coalesced global reads.
        // ---------------------------------------------------------------------
        for (int idx = t; idx < BM * BK; idx += NT) {
            const int a_row = idx / BK;      // row inside As (width = BK)
            const int a_col = idx % BK;      // col inside As
            As[a_row][a_col] = A[(block_row + a_row) * K + (bk + a_col)];   // global A is M x K
        }

        for (int idx = t; idx < BK * BN; idx += NT) {
            const int b_row = idx / BN;      // row inside Bs (width = BN)
            const int b_col = idx % BN;      // col inside Bs
            Bs[b_row][b_col] = B[(bk + b_row) * N + (block_col + b_col)];   // global B is K x N
        }

        // Wait until the entire block finishes loading As and Bs before any thread reads them
        __syncthreads();

        // ---------------------------------------------------------------------
        // 4. Inner Loop: Outer Product & Register Reuse (Tab 4: regA x regB -> acc)
        //    At each step k = 0 .. BK - 1:
        //      - Read TM values from col k of As into regA[0..TM-1]
        //      - Read TN values from row k of Bs into regB[0..TN-1]
        //      - Compute all TM * TN FMAs purely in registers (0 extra SMEM reads!)
        //    SMEM reads per FMA = (TM + TN) / (TM * TN) = 1/TM + 1/TN (0.25 for 8x8 vs 1.125 in K4).
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                regA[m] = As[row_base + m][k];
            }
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                regB[n] = Bs[k][col_base + n];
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
    // 5. Write Back to Global C (Tab 5: Stage 5)
    //    Write this thread's TM x TN register patch to global C (M x N).
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            C[(block_row + row_base + m) * N + (block_col + col_base + n)] = acc[m][n];
        }
    }
}
