// Kernel 4: 1D tiling (Lecture 7). A block computes a BM x BN tile of C with BM * BN / TM threads; each thread owns TM
// elements of one column of the tile. The sizes arrive as -D flags: -DBM=64 -DBN=64 -DBK=8 -DTM=8, for example.
// Launch (fixed by a2.py): grid (N/BN, M/BM), block (BM * BN / TM). M % BM == N % BN == K % BK == 0.
// Before you write it: Problem 2.
#define NT (BM * BN / TM)            // threads in a block
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    // -------------------------------------------------------------------------
    // 1. Grid & Block coordinates (Tab 1: blockIdx)
    //    grid = (N / BN, M / BM) -> blockIdx.x walks columns (N), blockIdx.y walks rows (M)
    // -------------------------------------------------------------------------
    const int block_row = blockIdx.y * BM;   // first row of C this block computes
    const int block_col = blockIdx.x * BN;   // first col of C this block computes

    // -------------------------------------------------------------------------
    // 2. 1D Thread -> Output Tile ownership (Tab 2: threadIdx.x)
    //    Each thread owns TM vertical elements in ONE column of the BM x BN tile:
    //      col      = t % BN        -> consecutive threads sit side-by-side along N (coalesced!)
    //      row_base = (t / BN) * TM -> starting row inside the tile (owns row_base .. row_base + TM - 1)
    // -------------------------------------------------------------------------
    const int t = threadIdx.x;               // 0 .. NT - 1
    const int col = t % BN;
    const int row_base = (t / BN) * TM;

    // TM partial sums held in registers (one per row this thread owns)
    float acc[TM] = {0.0f};

    // Walk along K in chunks of BK
    for (int bk = 0; bk < K; bk += BK) {
        // ---------------------------------------------------------------------
        // 3. Cooperative Load into Shared Memory (Tab 3: Steps 1-7)
        //    Step 1 (Decouple): NT = BM*BN/TM may be <, ==, or > BM*BK (and BK*BN).
        //      Forget C-ownership here; treat all NT threads purely as a copy crew.
        //    Step 2 (Flatten 2D -> 1D): View As[BM][BK] as 0..(BM*BK-1) and Bs[BK][BN] as 0..(BK*BN-1).
        //    Step 3 (Strided loop): Start at idx = t, jump by NT each round until idx >= total.
        //      Handles NT < total (multiple rounds), NT == total (1 round), and NT > total (extra threads skip).
        //    Step 4 (Unflatten idx -> 2D): Divide and mod by the array's column width (BK for As, BN for Bs).
        //    Step 5 (Local -> Global): Shift by chunk origin: (block_row, bk) for A, (bk, block_col) for B.
        //    Step 6 (Coalescing): Consecutive threads (t, t+1, ...) get consecutive idx -> consecutive cols
        //      along K (in A) and N (in B), so warp reads coalesce automatically.
        // ---------------------------------------------------------------------
        for (int idx = t; idx < BM * BK; idx += NT) {
            const int a_row = idx / BK;      // Step 4: row inside As (width = BK)
            const int a_col = idx % BK;      // Step 4: col inside As
            As[a_row][a_col] = A[(block_row + a_row) * K + (bk + a_col)];   // Step 5: global A is M x K
        }

        for (int idx = t; idx < BK * BN; idx += NT) {
            const int b_row = idx / BN;      // Step 4: row inside Bs (width = BN)
            const int b_col = idx % BN;      // Step 4: col inside Bs
            Bs[b_row][b_col] = B[(bk + b_row) * N + (block_col + b_col)];   // Step 5: global B is K x N
        }

        // Step 7 (Handoff to compute): Wait until the entire block finishes loading As and Bs,
        // because each thread will now read cells that OTHER threads loaded.
        __syncthreads();

        // ---------------------------------------------------------------------
        // 4. Inner Loop & Register Reuse (Tab 4: k = 0 .. BK - 1)
        //    Load Bs[k][col] ONCE into a register (b_val), then multiply it with
        //    TM values from As -> (TM + 1) / TM = 1 + 1/TM SMEM reads per FMA (vs 2 in k3).
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float b_val = Bs[k][col];
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                acc[m] += As[row_base + m][k] * b_val;
            }
        }

        // Wait until all threads finish reading As and Bs before the next bk iteration overwrites them
        __syncthreads();
    }

    // Write this thread's TM register accumulators back to global C (M x N)
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        C[(block_row + row_base + m) * N + (block_col + col)] = acc[m];
    }
}
