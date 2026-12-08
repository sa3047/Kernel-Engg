// Kernel 7: warp tiling on top of kernel 6 (Lecture 9, Boehm's kernel 10). The BM x BN tile is split into WM x WN
// warp tiles, one for each warp. A warp tile is covered in WMITER x WNITER steps by sub-tiles of WSUBM x WSUBN; inside
// a sub-tile each of the warp's 32 threads owns a TM x TN patch, so each thread owns WMITER x WNITER patches.
// Sizes: -DBM -DBN -DBK -DWM -DWN -DWNITER -DTM -DTN; a2.py only sends sizes where every sub-tile is exactly 32
// patches and TN, BK, BM and BN are multiples of 4 (TM need not be).
// Launch (fixed by a2.py): grid (N/BN, M/BM), block (32 * (BM/WM) * (BN/WN)).
// Before you write it: Problem 5.
#define NT (32 * (BM / WM) * (BN / WN))
#define WMITER ((WM * WN) / (32 * TM * TN * WNITER))
#define WSUBM (WM / WMITER)
#define WSUBN (WN / WNITER)

extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    // -------------------------------------------------------------------------
    // Shared memory tiles (aligned to 16 bytes for float4 LDS.128 / STS.128):
    //   As[BK][BM]: A's BM x BK chunk stored TRANSPOSED (element A_chunk[m][k] at As[k][m]).
    //   Bs[BK][BN]: B's BK x BN chunk stored row-major  (element B_chunk[k][n] at Bs[k][n]).
    // -------------------------------------------------------------------------
    alignas(16) __shared__ float As[BK][BM];
    alignas(16) __shared__ float Bs[BK][BN];

    // -------------------------------------------------------------------------
    // 1. Level 1 — Grid & Block coordinates (Tab 2: blockIdx)
    //    grid = (N / BN, M / BM) -> blockIdx.x walks columns (N), blockIdx.y walks rows (M).
    //    This block owns C[block_row .. block_row + BM - 1][block_col .. block_col + BN - 1].
    // -------------------------------------------------------------------------
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    // -------------------------------------------------------------------------
    // 2. Level 2 & 4 — Thread -> Warp Tile (WM x WN) -> Lane Patch (TM x TN) (Tab 3)
    //    Blocks contain NT = 32 * (BM/WM) * (BN/WN) threads, grouped 32 at a time into warps.
    //    - Warp tiles are numbered across (N) then down (M) inside the BM x BN block tile.
    //    - Inside each WSUBM x WSUBN sub-tile, the warp's 32 lanes are numbered across (N)
    //      then down (M) by TM x TN patch.
    //    - Each thread repeats its (lane_row, lane_col) offset across WMITER x WNITER sub-tiles.
    // -------------------------------------------------------------------------
    const int t = threadIdx.x;                  // 0 .. NT - 1
    const int warp_id = t / 32;                 // which warp in this block
    const int lane_id = t % 32;                 // lane 0 .. 31 inside this warp

    constexpr int WARPS_PER_ROW = BN / WN;
    const int warp_row = (warp_id / WARPS_PER_ROW) * WM;
    const int warp_col = (warp_id % WARPS_PER_ROW) * WN;

    constexpr int LANES_PER_ROW = WSUBN / TN;   // patches across one sub-tile row
    const int lane_row = (lane_id / LANES_PER_ROW) * TM;
    const int lane_col = (lane_id % LANES_PER_ROW) * TN;

    // -------------------------------------------------------------------------
    // Register file for this thread (Tab 5):
    //   Each thread owns WMITER x WNITER patches of size TM x TN:
    //     acc[wsub_m * TM + m][wsub_n * TN + n] holds partial sums.
    //   Loading regA[WMITER * TM] and regB[WNITER * TN] once per k-step reuses
    //   each A value across all WNITER sub-tiles and each B value across all WMITER sub-tiles.
    // -------------------------------------------------------------------------
    float acc[WMITER * TM][WNITER * TN] = {};
    float regA[WMITER * TM];
    float regB[WNITER * TN];

    // Number of 4-float (16-byte) vectors across one row and across the whole chunk
    constexpr int A_VEC_PER_ROW = BK / 4;
    constexpr int B_VEC_PER_ROW = BN / 4;
    constexpr int A_TOTAL_VECS  = (BM * BK) / 4;
    constexpr int B_TOTAL_VECS  = (BK * BN) / 4;

    // Walk along K in chunks of BK
    for (int bk = 0; bk < K; bk += BK) {
        // ---------------------------------------------------------------------
        // 3a. Cooperative float4 Load of A + Transpose into As[BK][BM] (Tab 4)
        //     Decoupled from warp-tile output ownership: all NT threads act as
        //     a flat 1D copy crew striding by NT over A_TOTAL_VECS float4 packets.
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int idx = t; idx < A_TOTAL_VECS; idx += NT) {
            const int a_row = idx / A_VEC_PER_ROW;         // 0 .. BM - 1
            const int a_col = (idx % A_VEC_PER_ROW) * 4;   // 0, 4, ..., BK - 4
            const float4 tmp = reinterpret_cast<const float4*>(
                &A[(block_row + a_row) * K + (bk + a_col)])[0];
            As[a_col + 0][a_row] = tmp.x;
            As[a_col + 1][a_row] = tmp.y;
            As[a_col + 2][a_row] = tmp.z;
            As[a_col + 3][a_row] = tmp.w;
        }

        // ---------------------------------------------------------------------
        // 3b. Cooperative float4 Load of B into Bs[BK][BN] (Tab 4)
        //     Already row-major along N -> LDG.128 directly into STS.128.
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int idx = t; idx < B_TOTAL_VECS; idx += NT) {
            const int b_row = idx / B_VEC_PER_ROW;         // 0 .. BK - 1
            const int b_col = (idx % B_VEC_PER_ROW) * 4;   // 0, 4, ..., BN - 4
            reinterpret_cast<float4*>(&Bs[b_row][b_col])[0] =
                reinterpret_cast<const float4*>(
                    &B[(bk + b_row) * N + (block_col + b_col)])[0];
        }

        // Wait until the entire block finishes populating As and Bs
        __syncthreads();

        // ---------------------------------------------------------------------
        // 4. Inner Loop: Warp-Tiled SMEM Reads + Multi-Subtile Outer Products (Tab 5)
        //    At each step k = 0 .. BK - 1:
        //      - Fetch WMITER slices of TM values from As[k] (float4 if TM % 4 == 0, else scalar)
        //      - Fetch WNITER slices of TN values from Bs[k] (always float4, since TN % 4 == 0)
        //      - Accumulate all (WMITER * TM) x (WNITER * TN) FMAs purely in registers
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int wsub_m = 0; wsub_m < WMITER; ++wsub_m) {
                const int a_row_base = warp_row + wsub_m * WSUBM + lane_row;
                if constexpr (TM % 4 == 0) {
                    #pragma unroll
                    for (int m = 0; m < TM; m += 4) {
                        const float4 a_vec = reinterpret_cast<const float4*>(&As[k][a_row_base + m])[0];
                        regA[wsub_m * TM + m + 0] = a_vec.x;
                        regA[wsub_m * TM + m + 1] = a_vec.y;
                        regA[wsub_m * TM + m + 2] = a_vec.z;
                        regA[wsub_m * TM + m + 3] = a_vec.w;
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        regA[wsub_m * TM + m] = As[k][a_row_base + m];
                    }
                }
            }

            #pragma unroll
            for (int wsub_n = 0; wsub_n < WNITER; ++wsub_n) {
                const int b_col_base = warp_col + wsub_n * WSUBN + lane_col;
                #pragma unroll
                for (int n = 0; n < TN; n += 4) {
                    const float4 b_vec = reinterpret_cast<const float4*>(&Bs[k][b_col_base + n])[0];
                    regB[wsub_n * TN + n + 0] = b_vec.x;
                    regB[wsub_n * TN + n + 1] = b_vec.y;
                    regB[wsub_n * TN + n + 2] = b_vec.z;
                    regB[wsub_n * TN + n + 3] = b_vec.w;
                }
            }

            #pragma unroll
            for (int wsub_m = 0; wsub_m < WMITER; ++wsub_m) {
                #pragma unroll
                for (int wsub_n = 0; wsub_n < WNITER; ++wsub_n) {
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        #pragma unroll
                        for (int n = 0; n < TN; ++n) {
                            acc[wsub_m * TM + m][wsub_n * TN + n] +=
                                regA[wsub_m * TM + m] * regB[wsub_n * TN + n];
                        }
                    }
                }
            }
        }

        // Wait until all warps finish reading As and Bs before loading the next bk chunk
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // 5. Vectorized Write Back to Global C via float4 STG.128 (Tab 6)
    //    Write each of this thread's WMITER x WNITER patches (TM x TN each)
    //    back to global C. TN is always a multiple of 4, so every row slice
    //    of every patch is 16-byte aligned.
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int wsub_m = 0; wsub_m < WMITER; ++wsub_m) {
        const int c_row_base = block_row + warp_row + wsub_m * WSUBM + lane_row;
        #pragma unroll
        for (int wsub_n = 0; wsub_n < WNITER; ++wsub_n) {
            const int c_col_base = block_col + warp_col + wsub_n * WSUBN + lane_col;
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; n += 4) {
                    reinterpret_cast<float4*>(&C[(c_row_base + m) * N + (c_col_base + n)])[0] =
                        make_float4(
                            acc[wsub_m * TM + m][wsub_n * TN + n + 0],
                            acc[wsub_m * TM + m][wsub_n * TN + n + 1],
                            acc[wsub_m * TM + m][wsub_n * TN + n + 2],
                            acc[wsub_m * TM + m][wsub_n * TN + n + 3]
                        );
                }
            }
        }
    }
}
