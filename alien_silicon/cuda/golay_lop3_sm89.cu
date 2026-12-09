// Auto-generated native sm_89 CUDA `lop3.b32` kernels from alien_superopt_results.json
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

template <int IMM8>
__device__ __forceinline__ uint32_t lop3_imm(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return d;
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// 128 MiB Cold-L2 GDDR6X flush kernel
extern "C" __global__ void flush_l2_kernel(uint32_t* buf, uint32_t n_words) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (uint32_t i = tid; i < n_words; i += stride) {
        acc ^= buf[i];
        buf[i] = acc + 1u;
    }
    if (tid == 0 && acc == 0xDEADBEEFu) buf[0] = acc;
}

// ============================================================================
// K1: SUPEROPTIMIZED BIT-SLICED `lop3.b32` VS NAIVE XOR2 LINEAR KERNELS
// ============================================================================

__device__ __forceinline__ void h6_par_lop3(const uint32_t x[6], uint32_t y[6]) {
    uint32_t w[12];
    #pragma unroll
    for (int i = 0; i < 6; ++i) w[i] = x[i];
    w[6] = lop3_imm<0x96>(w[3], w[4], w[1]);
    w[7] = lop3_imm<0x96>(w[2], w[5], w[1]);
    w[8] = lop3_imm<0x96>(w[6], w[7], w[1]);
    w[9] = lop3_imm<0x96>(w[5], w[6], w[0]);
    w[10] = lop3_imm<0x96>(w[3], w[7], w[0]);
    w[11] = lop3_imm<0x96>(w[3], w[5], w[0]);
    y[0] = w[11];
    y[1] = w[8];
    y[2] = w[7];
    y[3] = w[9];
    y[4] = w[6];
    y[5] = w[10];
}

__device__ __forceinline__ void h6_par_naive(const uint32_t x[6], uint32_t y[6]) {
    y[0] = x[0] ^ x[3] ^ x[5];
    y[1] = x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5];
    y[2] = x[1] ^ x[2] ^ x[5];
    y[3] = x[0] ^ x[1] ^ x[3] ^ x[4] ^ x[5];
    y[4] = x[1] ^ x[3] ^ x[4];
    y[5] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[5];
}

__device__ __forceinline__ void g24_par_lop3(const uint32_t x[12], uint32_t y[12]) {
    uint32_t w[33];
    #pragma unroll
    for (int i = 0; i < 12; ++i) w[i] = x[i];
    w[12] = lop3_imm<0x96>(w[1], w[7], w[11]);
    w[13] = lop3_imm<0x96>(w[8], w[4], w[12]);
    w[14] = lop3_imm<0x96>(w[6], w[13], w[0]);
    w[15] = lop3_imm<0x96>(w[2], w[8], w[10]);
    w[16] = lop3_imm<0x96>(w[13], w[15], w[3]);
    w[17] = lop3_imm<0x96>(w[1], w[6], w[9]);
    w[18] = lop3_imm<0x96>(w[15], w[17], w[12]);
    w[19] = lop3_imm<0x96>(w[0], w[2], w[5]);
    w[20] = lop3_imm<0x96>(w[18], w[19], w[12]);
    w[21] = lop3_imm<0x96>(w[19], w[11], w[17]);
    w[22] = lop3_imm<0x96>(w[16], w[21], w[5]);
    w[23] = lop3_imm<0x96>(w[14], w[21], w[12]);
    w[24] = lop3_imm<0x96>(w[20], w[9], w[4]);
    w[25] = lop3_imm<0x96>(w[15], w[24], w[3]);
    w[26] = lop3_imm<0x96>(w[22], w[24], w[19]);
    w[27] = lop3_imm<0x96>(w[3], w[5], w[6]);
    w[28] = lop3_imm<0x96>(w[24], w[27], w[23]);
    w[29] = lop3_imm<0x96>(w[12], w[27], w[9]);
    w[30] = lop3_imm<0x96>(w[4], w[8], w[10]);
    w[31] = lop3_imm<0x96>(w[27], w[30], w[11]);
    w[32] = lop3_imm<0x96>(w[19], w[30], w[7]);
    y[0] = w[25];
    y[1] = w[26];
    y[2] = w[20];
    y[3] = w[32];
    y[4] = w[22];
    y[5] = w[23];
    y[6] = w[14];
    y[7] = w[29];
    y[8] = w[16];
    y[9] = w[31];
    y[10] = w[28];
    y[11] = w[18];
}

__device__ __forceinline__ void g24_par_naive(const uint32_t x[12], uint32_t y[12]) {
    y[0] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5] ^ x[6];
    y[1] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[7] ^ x[8] ^ x[9];
    y[2] = x[0] ^ x[1] ^ x[5] ^ x[6] ^ x[8] ^ x[9] ^ x[10];
    y[3] = x[0] ^ x[2] ^ x[4] ^ x[5] ^ x[7] ^ x[8] ^ x[10];
    y[4] = x[0] ^ x[3] ^ x[4] ^ x[6] ^ x[7] ^ x[9] ^ x[10];
    y[5] = x[1] ^ x[2] ^ x[4] ^ x[5] ^ x[8] ^ x[9] ^ x[11];
    y[6] = x[0] ^ x[1] ^ x[4] ^ x[6] ^ x[7] ^ x[8] ^ x[11];
    y[7] = x[1] ^ x[3] ^ x[5] ^ x[6] ^ x[7] ^ x[9] ^ x[11];
    y[8] = x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[7] ^ x[10] ^ x[11];
    y[9] = x[3] ^ x[4] ^ x[5] ^ x[6] ^ x[8] ^ x[10] ^ x[11];
    y[10] = x[0] ^ x[2] ^ x[3] ^ x[5] ^ x[9] ^ x[10] ^ x[11];
    y[11] = x[2] ^ x[6] ^ x[7] ^ x[8] ^ x[9] ^ x[10] ^ x[11];
}

__device__ __forceinline__ void g24_dual_lop3(const uint32_t x[12], uint32_t y[12]) {
    uint32_t w[32];
    #pragma unroll
    for (int i = 0; i < 12; ++i) w[i] = x[i];
    w[12] = lop3_imm<0x96>(w[1], w[6], w[8]);
    w[13] = lop3_imm<0x96>(w[12], w[5], w[7]);
    w[14] = lop3_imm<0x96>(w[2], w[13], w[0]);
    w[15] = lop3_imm<0x96>(w[10], w[12], w[3]);
    w[16] = lop3_imm<0x96>(w[14], w[15], w[9]);
    w[17] = lop3_imm<0x96>(w[9], w[13], w[4]);
    w[18] = lop3_imm<0x96>(w[16], w[17], w[8]);
    w[19] = lop3_imm<0x96>(w[4], w[10], w[11]);
    w[20] = lop3_imm<0x96>(w[17], w[19], w[1]);
    w[21] = lop3_imm<0x96>(w[15], w[19], w[7]);
    w[22] = lop3_imm<0x96>(w[2], w[17], w[12]);
    w[23] = lop3_imm<0x96>(w[21], w[22], w[8]);
    w[24] = lop3_imm<0x96>(w[20], w[22], w[13]);
    w[25] = lop3_imm<0x96>(w[23], w[20], w[14]);
    w[26] = lop3_imm<0x96>(w[12], w[25], w[11]);
    w[27] = lop3_imm<0x96>(w[22], w[26], w[15]);
    w[28] = lop3_imm<0x96>(w[17], w[25], w[3]);
    w[29] = lop3_imm<0x96>(w[13], w[8], w[12]);
    w[30] = lop3_imm<0x96>(w[28], w[29], w[15]);
    w[31] = lop3_imm<0x96>(w[27], w[29], w[25]);
    y[0] = w[18];
    y[1] = w[14];
    y[2] = w[26];
    y[3] = w[28];
    y[4] = w[30];
    y[5] = w[16];
    y[6] = w[27];
    y[7] = w[21];
    y[8] = w[23];
    y[9] = w[24];
    y[10] = w[31];
    y[11] = w[20];
}

__device__ __forceinline__ void g24_syn_lop3(const uint32_t x[24], uint32_t y[12]) {
    uint32_t w[52];
    #pragma unroll
    for (int i = 0; i < 24; ++i) w[i] = x[i];
    w[24] = lop3_imm<0x96>(w[4], w[6], w[8]);
    w[25] = lop3_imm<0x96>(w[11], w[5], w[24]);
    w[26] = w[10] ^ w[25];
    w[27] = lop3_imm<0x96>(w[0], w[1], w[5]);
    w[28] = lop3_imm<0x96>(w[10], w[27], w[7]);
    w[29] = lop3_imm<0x96>(w[3], w[9], w[28]);
    w[30] = w[2] ^ w[29];
    w[31] = lop3_imm<0x96>(w[11], w[30], w[7]);
    w[32] = lop3_imm<0x96>(w[10], w[30], w[8]);
    w[33] = lop3_imm<0x96>(w[9], w[24], w[7]);
    w[34] = w[4] ^ w[33];
    w[35] = lop3_imm<0x96>(w[10], w[11], w[2]);
    w[36] = lop3_imm<0x96>(w[6], w[35], w[0]);
    w[37] = lop3_imm<0x96>(w[28], w[36], w[4]);
    w[38] = lop3_imm<0x96>(w[26], w[37], w[4]);
    w[39] = lop3_imm<0x96>(w[11], w[38], w[8]);
    w[40] = lop3_imm<0x96>(w[32], w[33], w[12]);
    w[41] = lop3_imm<0x96>(w[5], w[32], w[13]);
    w[42] = lop3_imm<0x96>(w[28], w[34], w[14]);
    w[43] = lop3_imm<0x96>(w[27], w[38], w[15]);
    w[44] = lop3_imm<0x96>(w[31], w[37], w[16]);
    w[45] = lop3_imm<0x96>(w[34], w[37], w[17]);
    w[46] = lop3_imm<0x96>(w[26], w[28], w[18]);
    w[47] = lop3_imm<0x96>(w[30], w[36], w[19]);
    w[48] = lop3_imm<0x96>(w[3], w[39], w[20]);
    w[49] = lop3_imm<0x96>(w[3], w[26], w[21]);
    w[50] = lop3_imm<0x96>(w[1], w[31], w[22]);
    w[51] = lop3_imm<0x96>(w[34], w[35], w[23]);
    y[0] = w[40];
    y[1] = w[41];
    y[2] = w[42];
    y[3] = w[43];
    y[4] = w[44];
    y[5] = w[45];
    y[6] = w[46];
    y[7] = w[47];
    y[8] = w[48];
    y[9] = w[49];
    y[10] = w[50];
    y[11] = w[51];
}

__device__ __forceinline__ void g24_syn_naive(const uint32_t x[24], uint32_t y[12]) {
    y[0] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5] ^ x[6] ^ x[12];
    y[1] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[7] ^ x[8] ^ x[9] ^ x[13];
    y[2] = x[0] ^ x[1] ^ x[5] ^ x[6] ^ x[8] ^ x[9] ^ x[10] ^ x[14];
    y[3] = x[0] ^ x[2] ^ x[4] ^ x[5] ^ x[7] ^ x[8] ^ x[10] ^ x[15];
    y[4] = x[0] ^ x[3] ^ x[4] ^ x[6] ^ x[7] ^ x[9] ^ x[10] ^ x[16];
    y[5] = x[1] ^ x[2] ^ x[4] ^ x[5] ^ x[8] ^ x[9] ^ x[11] ^ x[17];
    y[6] = x[0] ^ x[1] ^ x[4] ^ x[6] ^ x[7] ^ x[8] ^ x[11] ^ x[18];
    y[7] = x[1] ^ x[3] ^ x[5] ^ x[6] ^ x[7] ^ x[9] ^ x[11] ^ x[19];
    y[8] = x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[7] ^ x[10] ^ x[11] ^ x[20];
    y[9] = x[3] ^ x[4] ^ x[5] ^ x[6] ^ x[8] ^ x[10] ^ x[11] ^ x[21];
    y[10] = x[0] ^ x[2] ^ x[3] ^ x[5] ^ x[9] ^ x[10] ^ x[11] ^ x[22];
    y[11] = x[2] ^ x[6] ^ x[7] ^ x[8] ^ x[9] ^ x[10] ^ x[11] ^ x[23];
}

__device__ __forceinline__ uint32_t csa_popcnt12_le3(const uint32_t x[12]) {
    uint32_t w[32];
    #pragma unroll
    for (int i = 0; i < 12; ++i) w[i] = x[i];
    w[12] = lop3_imm<0x96>(w[0], w[1], w[2]);
    w[13] = lop3_imm<0xE8>(w[0], w[1], w[2]);
    w[14] = lop3_imm<0x96>(w[3], w[4], w[5]);
    w[15] = lop3_imm<0xE8>(w[3], w[4], w[5]);
    w[16] = lop3_imm<0x96>(w[6], w[7], w[8]);
    w[17] = lop3_imm<0xE8>(w[6], w[7], w[8]);
    w[18] = lop3_imm<0x96>(w[9], w[10], w[11]);
    w[19] = lop3_imm<0xE8>(w[9], w[10], w[11]);
    w[20] = lop3_imm<0x96>(w[12], w[14], w[16]);
    w[21] = lop3_imm<0xE8>(w[12], w[14], w[16]);
    w[22] = lop3_imm<0xC0>(w[20], w[18], w[0]);
    w[23] = lop3_imm<0xFE>(w[13], w[15], w[17]);
    w[24] = lop3_imm<0xE8>(w[13], w[15], w[17]);
    w[25] = lop3_imm<0xFE>(w[19], w[21], w[22]);
    w[26] = lop3_imm<0xE8>(w[19], w[21], w[22]);
    w[27] = lop3_imm<0xF8>(w[24], w[23], w[25]);
    w[28] = lop3_imm<0x03>(w[27], w[26], w[0]);
    return w[28];
}

extern "C" __global__ void k1_h6_par_verify(const uint32_t* in_soa, uint32_t* out_slp, uint32_t* out_naive, uint32_t n_blocks) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t x[6], y1[6], y2[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) x[i] = in_soa[i * n_blocks + tid];
    h6_par_lop3(x, y1);
    h6_par_naive(x, y2);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        out_slp[i * n_blocks + tid] = y1[i];
        out_naive[i * n_blocks + tid] = y2[i];
    }
}

extern "C" __global__ void k1_g24_par_verify(const uint32_t* in_soa, uint32_t* out_slp, uint32_t* out_naive, uint32_t n_blocks) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t x[12], y1[12], y2[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) x[i] = in_soa[i * n_blocks + tid];
    g24_par_lop3(x, y1);
    g24_par_naive(x, y2);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        out_slp[i * n_blocks + tid] = y1[i];
        out_naive[i * n_blocks + tid] = y2[i];
    }
}

extern "C" __global__ void k1_g24_syn_verify(const uint32_t* in_soa, uint32_t* out_slp, uint32_t* out_naive, uint32_t n_blocks) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t x[24], y1[12], y2[12];
    #pragma unroll
    for (int i = 0; i < 24; ++i) x[i] = in_soa[i * n_blocks + tid];
    g24_syn_lop3(x, y1);
    g24_syn_naive(x, y2);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        out_slp[i * n_blocks + tid] = y1[i];
        out_naive[i * n_blocks + tid] = y2[i];
    }
}

// Compute-bound peak kernels (N_ITERS chained iterations per thread, 32 cw/thread -> pure SM LOP3 throughput!)
extern "C" __global__ void k1_h6_peak_lop3(uint32_t* sink, uint32_t n_threads, uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[6], y[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {
        h6_par_lop3(x, y);
        #pragma unroll
        for (int i = 0; i < 6; ++i) x[i] = y[(i + 1) % 6] ^ (it + i);
    }
    sink[tid] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5];
}

extern "C" __global__ void k1_h6_peak_naive(uint32_t* sink, uint32_t n_threads, uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[6], y[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {
        h6_par_naive(x, y);
        #pragma unroll
        for (int i = 0; i < 6; ++i) x[i] = y[(i + 1) % 6] ^ (it + i);
    }
    sink[tid] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5];
}

extern "C" __global__ void k1_g24_par_peak_lop3(uint32_t* sink, uint32_t n_threads, uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[12], y[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {
        g24_par_lop3(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) x[i] = y[(i + 1) % 12] ^ (it + i);
    }
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 12; ++i) acc ^= x[i];
    sink[tid] = acc;
}

extern "C" __global__ void k1_g24_par_peak_naive(uint32_t* sink, uint32_t n_threads, uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[12], y[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {
        g24_par_naive(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) x[i] = y[(i + 1) % 12] ^ (it + i);
    }
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 12; ++i) acc ^= x[i];
    sink[tid] = acc;
}

extern "C" __global__ void k1_g24_syn_peak_lop3(uint32_t* sink, uint32_t n_threads, uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[24], y[12];
    #pragma unroll
    for (int i = 0; i < 24; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {
        g24_syn_lop3(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            x[i]      ^= y[i];
            x[i + 12] ^= y[(i + 5) % 12] + it;
        }
    }
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc ^= x[i];
    sink[tid] = acc;
}

extern "C" __global__ void k1_g24_syn_peak_naive(uint32_t* sink, uint32_t n_threads, uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[24], y[12];
    #pragma unroll
    for (int i = 0; i < 24; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {
        g24_syn_naive(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            x[i]      ^= y[i];
            x[i + 12] ^= y[(i + 5) % 12] + it;
        }
    }
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc ^= x[i];
    sink[tid] = acc;
}

// ============================================================================
// K2: GOLAY G24 BOUNDED-DISTANCE DECODERS (ZERO-LUT LOP3 BIT-SLICED VS SMEM LUT!)
// ============================================================================

__device__ __forceinline__ void g24_bdd_lop3_32x(
    const uint32_t r[24], uint32_t c_out[24], uint32_t* wt4_mask_out)
{
    uint32_t s1[12], s2[12];
    g24_syn_lop3(r, s1);
    g24_dual_lop3(s1, s2);
    uint32_t mr = csa_popcnt12_le3(s1);
    uint32_t ml = csa_popcnt12_le3(s2);
    uint32_t pL_c0 = lop3_imm<0x69>(s1[0], s1[1], s1[2]);
    uint32_t pL_c1 = lop3_imm<0x17>(s1[0], s1[1], s1[2]);
    uint32_t pL_c2 = lop3_imm<0x96>(s1[3], s1[4], s1[5]);
    uint32_t pL_c3 = lop3_imm<0x2B>(s1[3], s1[4], s1[5]);
    uint32_t pL_c4 = lop3_imm<0x69>(s1[6], s1[7], s1[8]);
    uint32_t pL_c5 = lop3_imm<0x8E>(s1[6], s1[7], s1[8]);
    uint32_t pL_c6 = lop3_imm<0x69>(s1[9], s1[10], s1[11]);
    uint32_t pL_c7 = lop3_imm<0xB2>(s1[9], s1[10], s1[11]);
    uint32_t pL_r0_v0 = lop3_imm<0x96>(pL_c0, pL_c2, pL_c4);
    uint32_t pL_r0_k4 = lop3_imm<0xE8>(pL_c0, pL_c2, pL_c4);
    uint32_t pL_r0_k5 = lop3_imm<0xC0>(pL_r0_v0, pL_c6, s1[0]);
    uint32_t pL_r0_anyA = lop3_imm<0xFE>(pL_c1, pL_c3, pL_c5);
    uint32_t pL_r0_twoA = lop3_imm<0xE8>(pL_c1, pL_c3, pL_c5);
    uint32_t pL_r0_anyB = lop3_imm<0xFE>(pL_c7, pL_r0_k4, pL_r0_k5);
    uint32_t pL_r0_twoB = lop3_imm<0xE8>(pL_c7, pL_r0_k4, pL_r0_k5);
    uint32_t pL_r0_t1 = lop3_imm<0xF8>(pL_r0_twoA, pL_r0_anyA, pL_r0_anyB);
    uint32_t pL_r0_c0 = lop3_imm<0x3C>(pL_r0_v0, pL_c6, s1[0]);
    uint32_t pL_r0_p3 = lop3_imm<0xA8>(pL_r0_anyA, pL_r0_anyB, pL_r0_c0);
    uint32_t pL_r0_le2 = lop3_imm<0x01>(pL_r0_t1, pL_r0_twoB, pL_r0_p3);
    uint32_t pL_hit_0 = pL_r0_le2;
    uint32_t pL_c8 = lop3_imm<0x69>(s1[3], s1[4], s1[5]);
    uint32_t pL_c9 = lop3_imm<0xD4>(s1[3], s1[4], s1[5]);
    uint32_t pL_c10 = lop3_imm<0x17>(s1[6], s1[7], s1[8]);
    uint32_t pL_c11 = lop3_imm<0x96>(s1[9], s1[10], s1[11]);
    uint32_t pL_c12 = lop3_imm<0xE8>(s1[9], s1[10], s1[11]);
    uint32_t pL_r1_v0 = lop3_imm<0x96>(pL_c0, pL_c8, pL_c4);
    uint32_t pL_r1_k4 = lop3_imm<0xE8>(pL_c0, pL_c8, pL_c4);
    uint32_t pL_r1_k5 = lop3_imm<0xC0>(pL_r1_v0, pL_c11, s1[0]);
    uint32_t pL_r1_anyA = lop3_imm<0xFE>(pL_c1, pL_c9, pL_c10);
    uint32_t pL_r1_twoA = lop3_imm<0xE8>(pL_c1, pL_c9, pL_c10);
    uint32_t pL_r1_anyB = lop3_imm<0xFE>(pL_c12, pL_r1_k4, pL_r1_k5);
    uint32_t pL_r1_twoB = lop3_imm<0xE8>(pL_c12, pL_r1_k4, pL_r1_k5);
    uint32_t pL_r1_t1 = lop3_imm<0xF8>(pL_r1_twoA, pL_r1_anyA, pL_r1_anyB);
    uint32_t pL_r1_c0 = lop3_imm<0x3C>(pL_r1_v0, pL_c11, s1[0]);
    uint32_t pL_r1_p3 = lop3_imm<0xA8>(pL_r1_anyA, pL_r1_anyB, pL_r1_c0);
    uint32_t pL_r1_le2 = lop3_imm<0x01>(pL_r1_t1, pL_r1_twoB, pL_r1_p3);
    uint32_t pL_hit_1 = pL_r1_le2;
    uint32_t pL_c13 = lop3_imm<0x96>(s1[0], s1[1], s1[2]);
    uint32_t pL_c14 = lop3_imm<0x2B>(s1[0], s1[1], s1[2]);
    uint32_t pL_c15 = lop3_imm<0x4D>(s1[3], s1[4], s1[5]);
    uint32_t pL_c16 = lop3_imm<0xD4>(s1[6], s1[7], s1[8]);
    uint32_t pL_c17 = lop3_imm<0x71>(s1[9], s1[10], s1[11]);
    uint32_t pL_r2_v0 = lop3_imm<0x96>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r2_k4 = lop3_imm<0xE8>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r2_k5 = lop3_imm<0xC0>(pL_r2_v0, pL_c11, s1[0]);
    uint32_t pL_r2_anyA = lop3_imm<0xFE>(pL_c14, pL_c15, pL_c16);
    uint32_t pL_r2_twoA = lop3_imm<0xE8>(pL_c14, pL_c15, pL_c16);
    uint32_t pL_r2_anyB = lop3_imm<0xFE>(pL_c17, pL_r2_k4, pL_r2_k5);
    uint32_t pL_r2_twoB = lop3_imm<0xE8>(pL_c17, pL_r2_k4, pL_r2_k5);
    uint32_t pL_r2_t1 = lop3_imm<0xF8>(pL_r2_twoA, pL_r2_anyA, pL_r2_anyB);
    uint32_t pL_r2_c0 = lop3_imm<0x3C>(pL_r2_v0, pL_c11, s1[0]);
    uint32_t pL_r2_p3 = lop3_imm<0xA8>(pL_r2_anyA, pL_r2_anyB, pL_r2_c0);
    uint32_t pL_r2_le2 = lop3_imm<0x01>(pL_r2_t1, pL_r2_twoB, pL_r2_p3);
    uint32_t pL_hit_2 = pL_r2_le2;
    uint32_t pL_c18 = lop3_imm<0xB2>(s1[3], s1[4], s1[5]);
    uint32_t pL_c19 = lop3_imm<0x96>(s1[6], s1[7], s1[8]);
    uint32_t pL_c20 = lop3_imm<0x71>(s1[6], s1[7], s1[8]);
    uint32_t pL_c21 = lop3_imm<0x2B>(s1[9], s1[10], s1[11]);
    uint32_t pL_r3_v0 = lop3_imm<0x96>(pL_c13, pL_c8, pL_c19);
    uint32_t pL_r3_k4 = lop3_imm<0xE8>(pL_c13, pL_c8, pL_c19);
    uint32_t pL_r3_k5 = lop3_imm<0xC0>(pL_r3_v0, pL_c11, s1[0]);
    uint32_t pL_r3_anyA = lop3_imm<0xFE>(pL_c14, pL_c18, pL_c20);
    uint32_t pL_r3_twoA = lop3_imm<0xE8>(pL_c14, pL_c18, pL_c20);
    uint32_t pL_r3_anyB = lop3_imm<0xFE>(pL_c21, pL_r3_k4, pL_r3_k5);
    uint32_t pL_r3_twoB = lop3_imm<0xE8>(pL_c21, pL_r3_k4, pL_r3_k5);
    uint32_t pL_r3_t1 = lop3_imm<0xF8>(pL_r3_twoA, pL_r3_anyA, pL_r3_anyB);
    uint32_t pL_r3_c0 = lop3_imm<0x3C>(pL_r3_v0, pL_c11, s1[0]);
    uint32_t pL_r3_p3 = lop3_imm<0xA8>(pL_r3_anyA, pL_r3_anyB, pL_r3_c0);
    uint32_t pL_r3_le2 = lop3_imm<0x01>(pL_r3_t1, pL_r3_twoB, pL_r3_p3);
    uint32_t pL_hit_3 = pL_r3_le2;
    uint32_t pL_c22 = lop3_imm<0x8E>(s1[0], s1[1], s1[2]);
    uint32_t pL_c23 = lop3_imm<0x17>(s1[3], s1[4], s1[5]);
    uint32_t pL_c24 = lop3_imm<0x4D>(s1[6], s1[7], s1[8]);
    uint32_t pL_c25 = lop3_imm<0x8E>(s1[9], s1[10], s1[11]);
    uint32_t pL_r4_v0 = lop3_imm<0x96>(pL_c0, pL_c8, pL_c19);
    uint32_t pL_r4_k4 = lop3_imm<0xE8>(pL_c0, pL_c8, pL_c19);
    uint32_t pL_r4_k5 = lop3_imm<0xC0>(pL_r4_v0, pL_c6, s1[0]);
    uint32_t pL_r4_anyA = lop3_imm<0xFE>(pL_c22, pL_c23, pL_c24);
    uint32_t pL_r4_twoA = lop3_imm<0xE8>(pL_c22, pL_c23, pL_c24);
    uint32_t pL_r4_anyB = lop3_imm<0xFE>(pL_c25, pL_r4_k4, pL_r4_k5);
    uint32_t pL_r4_twoB = lop3_imm<0xE8>(pL_c25, pL_r4_k4, pL_r4_k5);
    uint32_t pL_r4_t1 = lop3_imm<0xF8>(pL_r4_twoA, pL_r4_anyA, pL_r4_anyB);
    uint32_t pL_r4_c0 = lop3_imm<0x3C>(pL_r4_v0, pL_c6, s1[0]);
    uint32_t pL_r4_p3 = lop3_imm<0xA8>(pL_r4_anyA, pL_r4_anyB, pL_r4_c0);
    uint32_t pL_r4_le2 = lop3_imm<0x01>(pL_r4_t1, pL_r4_twoB, pL_r4_p3);
    uint32_t pL_hit_4 = pL_r4_le2;
    uint32_t pL_c26 = lop3_imm<0x4D>(s1[0], s1[1], s1[2]);
    uint32_t pL_c27 = lop3_imm<0xB2>(s1[6], s1[7], s1[8]);
    uint32_t pL_r5_v0 = lop3_imm<0x96>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r5_k4 = lop3_imm<0xE8>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r5_k5 = lop3_imm<0xC0>(pL_r5_v0, pL_c11, s1[0]);
    uint32_t pL_r5_anyA = lop3_imm<0xFE>(pL_c26, pL_c15, pL_c27);
    uint32_t pL_r5_twoA = lop3_imm<0xE8>(pL_c26, pL_c15, pL_c27);
    uint32_t pL_r5_anyB = lop3_imm<0xFE>(pL_c21, pL_r5_k4, pL_r5_k5);
    uint32_t pL_r5_twoB = lop3_imm<0xE8>(pL_c21, pL_r5_k4, pL_r5_k5);
    uint32_t pL_r5_t1 = lop3_imm<0xF8>(pL_r5_twoA, pL_r5_anyA, pL_r5_anyB);
    uint32_t pL_r5_c0 = lop3_imm<0x3C>(pL_r5_v0, pL_c11, s1[0]);
    uint32_t pL_r5_p3 = lop3_imm<0xA8>(pL_r5_anyA, pL_r5_anyB, pL_r5_c0);
    uint32_t pL_r5_le2 = lop3_imm<0x01>(pL_r5_t1, pL_r5_twoB, pL_r5_p3);
    uint32_t pL_hit_5 = pL_r5_le2;
    uint32_t pL_c28 = lop3_imm<0x2B>(s1[6], s1[7], s1[8]);
    uint32_t pL_c29 = lop3_imm<0x4D>(s1[9], s1[10], s1[11]);
    uint32_t pL_r6_v0 = lop3_imm<0x96>(pL_c13, pL_c8, pL_c19);
    uint32_t pL_r6_k4 = lop3_imm<0xE8>(pL_c13, pL_c8, pL_c19);
    uint32_t pL_r6_k5 = lop3_imm<0xC0>(pL_r6_v0, pL_c11, s1[0]);
    uint32_t pL_r6_anyA = lop3_imm<0xFE>(pL_c26, pL_c18, pL_c28);
    uint32_t pL_r6_twoA = lop3_imm<0xE8>(pL_c26, pL_c18, pL_c28);
    uint32_t pL_r6_anyB = lop3_imm<0xFE>(pL_c29, pL_r6_k4, pL_r6_k5);
    uint32_t pL_r6_twoB = lop3_imm<0xE8>(pL_c29, pL_r6_k4, pL_r6_k5);
    uint32_t pL_r6_t1 = lop3_imm<0xF8>(pL_r6_twoA, pL_r6_anyA, pL_r6_anyB);
    uint32_t pL_r6_c0 = lop3_imm<0x3C>(pL_r6_v0, pL_c11, s1[0]);
    uint32_t pL_r6_p3 = lop3_imm<0xA8>(pL_r6_anyA, pL_r6_anyB, pL_r6_c0);
    uint32_t pL_r6_le2 = lop3_imm<0x01>(pL_r6_t1, pL_r6_twoB, pL_r6_p3);
    uint32_t pL_hit_6 = pL_r6_le2;
    uint32_t pL_c30 = lop3_imm<0xB2>(s1[0], s1[1], s1[2]);
    uint32_t pL_c31 = lop3_imm<0xD4>(s1[9], s1[10], s1[11]);
    uint32_t pL_r7_v0 = lop3_imm<0x96>(pL_c0, pL_c2, pL_c4);
    uint32_t pL_r7_k4 = lop3_imm<0xE8>(pL_c0, pL_c2, pL_c4);
    uint32_t pL_r7_k5 = lop3_imm<0xC0>(pL_r7_v0, pL_c6, s1[0]);
    uint32_t pL_r7_anyA = lop3_imm<0xFE>(pL_c30, pL_c3, pL_c10);
    uint32_t pL_r7_twoA = lop3_imm<0xE8>(pL_c30, pL_c3, pL_c10);
    uint32_t pL_r7_anyB = lop3_imm<0xFE>(pL_c31, pL_r7_k4, pL_r7_k5);
    uint32_t pL_r7_twoB = lop3_imm<0xE8>(pL_c31, pL_r7_k4, pL_r7_k5);
    uint32_t pL_r7_t1 = lop3_imm<0xF8>(pL_r7_twoA, pL_r7_anyA, pL_r7_anyB);
    uint32_t pL_r7_c0 = lop3_imm<0x3C>(pL_r7_v0, pL_c6, s1[0]);
    uint32_t pL_r7_p3 = lop3_imm<0xA8>(pL_r7_anyA, pL_r7_anyB, pL_r7_c0);
    uint32_t pL_r7_le2 = lop3_imm<0x01>(pL_r7_t1, pL_r7_twoB, pL_r7_p3);
    uint32_t pL_hit_7 = pL_r7_le2;
    uint32_t pL_c32 = lop3_imm<0x71>(s1[0], s1[1], s1[2]);
    uint32_t pL_r8_v0 = lop3_imm<0x96>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r8_k4 = lop3_imm<0xE8>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r8_k5 = lop3_imm<0xC0>(pL_r8_v0, pL_c11, s1[0]);
    uint32_t pL_r8_anyA = lop3_imm<0xFE>(pL_c32, pL_c15, pL_c5);
    uint32_t pL_r8_twoA = lop3_imm<0xE8>(pL_c32, pL_c15, pL_c5);
    uint32_t pL_r8_anyB = lop3_imm<0xFE>(pL_c29, pL_r8_k4, pL_r8_k5);
    uint32_t pL_r8_twoB = lop3_imm<0xE8>(pL_c29, pL_r8_k4, pL_r8_k5);
    uint32_t pL_r8_t1 = lop3_imm<0xF8>(pL_r8_twoA, pL_r8_anyA, pL_r8_anyB);
    uint32_t pL_r8_c0 = lop3_imm<0x3C>(pL_r8_v0, pL_c11, s1[0]);
    uint32_t pL_r8_p3 = lop3_imm<0xA8>(pL_r8_anyA, pL_r8_anyB, pL_r8_c0);
    uint32_t pL_r8_le2 = lop3_imm<0x01>(pL_r8_t1, pL_r8_twoB, pL_r8_p3);
    uint32_t pL_hit_8 = pL_r8_le2;
    uint32_t pL_c33 = lop3_imm<0x71>(s1[3], s1[4], s1[5]);
    uint32_t pL_r9_v0 = lop3_imm<0x96>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r9_k4 = lop3_imm<0xE8>(pL_c13, pL_c2, pL_c4);
    uint32_t pL_r9_k5 = lop3_imm<0xC0>(pL_r9_v0, pL_c11, s1[0]);
    uint32_t pL_r9_anyA = lop3_imm<0xFE>(pL_c32, pL_c33, pL_c27);
    uint32_t pL_r9_twoA = lop3_imm<0xE8>(pL_c32, pL_c33, pL_c27);
    uint32_t pL_r9_anyB = lop3_imm<0xFE>(pL_c17, pL_r9_k4, pL_r9_k5);
    uint32_t pL_r9_twoB = lop3_imm<0xE8>(pL_c17, pL_r9_k4, pL_r9_k5);
    uint32_t pL_r9_t1 = lop3_imm<0xF8>(pL_r9_twoA, pL_r9_anyA, pL_r9_anyB);
    uint32_t pL_r9_c0 = lop3_imm<0x3C>(pL_r9_v0, pL_c11, s1[0]);
    uint32_t pL_r9_p3 = lop3_imm<0xA8>(pL_r9_anyA, pL_r9_anyB, pL_r9_c0);
    uint32_t pL_r9_le2 = lop3_imm<0x01>(pL_r9_t1, pL_r9_twoB, pL_r9_p3);
    uint32_t pL_hit_9 = pL_r9_le2;
    uint32_t pL_c34 = lop3_imm<0xD4>(s1[0], s1[1], s1[2]);
    uint32_t pL_c35 = lop3_imm<0x17>(s1[9], s1[10], s1[11]);
    uint32_t pL_r10_v0 = lop3_imm<0x96>(pL_c0, pL_c2, pL_c4);
    uint32_t pL_r10_k4 = lop3_imm<0xE8>(pL_c0, pL_c2, pL_c4);
    uint32_t pL_r10_k5 = lop3_imm<0xC0>(pL_r10_v0, pL_c6, s1[0]);
    uint32_t pL_r10_anyA = lop3_imm<0xFE>(pL_c34, pL_c3, pL_c16);
    uint32_t pL_r10_twoA = lop3_imm<0xE8>(pL_c34, pL_c3, pL_c16);
    uint32_t pL_r10_anyB = lop3_imm<0xFE>(pL_c35, pL_r10_k4, pL_r10_k5);
    uint32_t pL_r10_twoB = lop3_imm<0xE8>(pL_c35, pL_r10_k4, pL_r10_k5);
    uint32_t pL_r10_t1 = lop3_imm<0xF8>(pL_r10_twoA, pL_r10_anyA, pL_r10_anyB);
    uint32_t pL_r10_c0 = lop3_imm<0x3C>(pL_r10_v0, pL_c6, s1[0]);
    uint32_t pL_r10_p3 = lop3_imm<0xA8>(pL_r10_anyA, pL_r10_anyB, pL_r10_c0);
    uint32_t pL_r10_le2 = lop3_imm<0x01>(pL_r10_t1, pL_r10_twoB, pL_r10_p3);
    uint32_t pL_hit_10 = pL_r10_le2;
    uint32_t pL_c36 = lop3_imm<0xE8>(s1[0], s1[1], s1[2]);
    uint32_t pL_r11_v0 = lop3_imm<0x96>(pL_c13, pL_c8, pL_c4);
    uint32_t pL_r11_k4 = lop3_imm<0xE8>(pL_c13, pL_c8, pL_c4);
    uint32_t pL_r11_k5 = lop3_imm<0xC0>(pL_r11_v0, pL_c6, s1[0]);
    uint32_t pL_r11_anyA = lop3_imm<0xFE>(pL_c36, pL_c9, pL_c10);
    uint32_t pL_r11_twoA = lop3_imm<0xE8>(pL_c36, pL_c9, pL_c10);
    uint32_t pL_r11_anyB = lop3_imm<0xFE>(pL_c35, pL_r11_k4, pL_r11_k5);
    uint32_t pL_r11_twoB = lop3_imm<0xE8>(pL_c35, pL_r11_k4, pL_r11_k5);
    uint32_t pL_r11_t1 = lop3_imm<0xF8>(pL_r11_twoA, pL_r11_anyA, pL_r11_anyB);
    uint32_t pL_r11_c0 = lop3_imm<0x3C>(pL_r11_v0, pL_c6, s1[0]);
    uint32_t pL_r11_p3 = lop3_imm<0xA8>(pL_r11_anyA, pL_r11_anyB, pL_r11_c0);
    uint32_t pL_r11_le2 = lop3_imm<0x01>(pL_r11_t1, pL_r11_twoB, pL_r11_p3);
    uint32_t pL_hit_11 = pL_r11_le2;
    uint32_t pR_c0 = lop3_imm<0x69>(s2[0], s2[1], s2[2]);
    uint32_t pR_c1 = lop3_imm<0x17>(s2[0], s2[1], s2[2]);
    uint32_t pR_c2 = lop3_imm<0x69>(s2[3], s2[4], s2[5]);
    uint32_t pR_c3 = lop3_imm<0x17>(s2[3], s2[4], s2[5]);
    uint32_t pR_c4 = lop3_imm<0x69>(s2[6], s2[7], s2[8]);
    uint32_t pR_c5 = lop3_imm<0x8E>(s2[6], s2[7], s2[8]);
    uint32_t pR_c6 = lop3_imm<0x96>(s2[9], s2[10], s2[11]);
    uint32_t pR_c7 = lop3_imm<0xE8>(s2[9], s2[10], s2[11]);
    uint32_t pR_r0_v0 = lop3_imm<0x96>(pR_c0, pR_c2, pR_c4);
    uint32_t pR_r0_k4 = lop3_imm<0xE8>(pR_c0, pR_c2, pR_c4);
    uint32_t pR_r0_k5 = lop3_imm<0xC0>(pR_r0_v0, pR_c6, s2[0]);
    uint32_t pR_r0_anyA = lop3_imm<0xFE>(pR_c1, pR_c3, pR_c5);
    uint32_t pR_r0_twoA = lop3_imm<0xE8>(pR_c1, pR_c3, pR_c5);
    uint32_t pR_r0_anyB = lop3_imm<0xFE>(pR_c7, pR_r0_k4, pR_r0_k5);
    uint32_t pR_r0_twoB = lop3_imm<0xE8>(pR_c7, pR_r0_k4, pR_r0_k5);
    uint32_t pR_r0_t1 = lop3_imm<0xF8>(pR_r0_twoA, pR_r0_anyA, pR_r0_anyB);
    uint32_t pR_r0_c0 = lop3_imm<0x3C>(pR_r0_v0, pR_c6, s2[0]);
    uint32_t pR_r0_p3 = lop3_imm<0xA8>(pR_r0_anyA, pR_r0_anyB, pR_r0_c0);
    uint32_t pR_r0_le2 = lop3_imm<0x01>(pR_r0_t1, pR_r0_twoB, pR_r0_p3);
    uint32_t pR_hit_0 = pR_r0_le2;
    uint32_t pR_c8 = lop3_imm<0x8E>(s2[3], s2[4], s2[5]);
    uint32_t pR_c9 = lop3_imm<0x96>(s2[6], s2[7], s2[8]);
    uint32_t pR_c10 = lop3_imm<0x71>(s2[6], s2[7], s2[8]);
    uint32_t pR_c11 = lop3_imm<0x69>(s2[9], s2[10], s2[11]);
    uint32_t pR_c12 = lop3_imm<0x8E>(s2[9], s2[10], s2[11]);
    uint32_t pR_r1_v0 = lop3_imm<0x96>(pR_c0, pR_c2, pR_c9);
    uint32_t pR_r1_k4 = lop3_imm<0xE8>(pR_c0, pR_c2, pR_c9);
    uint32_t pR_r1_k5 = lop3_imm<0xC0>(pR_r1_v0, pR_c11, s2[0]);
    uint32_t pR_r1_anyA = lop3_imm<0xFE>(pR_c1, pR_c8, pR_c10);
    uint32_t pR_r1_twoA = lop3_imm<0xE8>(pR_c1, pR_c8, pR_c10);
    uint32_t pR_r1_anyB = lop3_imm<0xFE>(pR_c12, pR_r1_k4, pR_r1_k5);
    uint32_t pR_r1_twoB = lop3_imm<0xE8>(pR_c12, pR_r1_k4, pR_r1_k5);
    uint32_t pR_r1_t1 = lop3_imm<0xF8>(pR_r1_twoA, pR_r1_anyA, pR_r1_anyB);
    uint32_t pR_r1_c0 = lop3_imm<0x3C>(pR_r1_v0, pR_c11, s2[0]);
    uint32_t pR_r1_p3 = lop3_imm<0xA8>(pR_r1_anyA, pR_r1_anyB, pR_r1_c0);
    uint32_t pR_r1_le2 = lop3_imm<0x01>(pR_r1_t1, pR_r1_twoB, pR_r1_p3);
    uint32_t pR_hit_1 = pR_r1_le2;
    uint32_t pR_c13 = lop3_imm<0x96>(s2[0], s2[1], s2[2]);
    uint32_t pR_c14 = lop3_imm<0x2B>(s2[0], s2[1], s2[2]);
    uint32_t pR_c15 = lop3_imm<0xD4>(s2[3], s2[4], s2[5]);
    uint32_t pR_c16 = lop3_imm<0x4D>(s2[6], s2[7], s2[8]);
    uint32_t pR_c17 = lop3_imm<0x2B>(s2[9], s2[10], s2[11]);
    uint32_t pR_r2_v0 = lop3_imm<0x96>(pR_c13, pR_c2, pR_c9);
    uint32_t pR_r2_k4 = lop3_imm<0xE8>(pR_c13, pR_c2, pR_c9);
    uint32_t pR_r2_k5 = lop3_imm<0xC0>(pR_r2_v0, pR_c6, s2[0]);
    uint32_t pR_r2_anyA = lop3_imm<0xFE>(pR_c14, pR_c15, pR_c16);
    uint32_t pR_r2_twoA = lop3_imm<0xE8>(pR_c14, pR_c15, pR_c16);
    uint32_t pR_r2_anyB = lop3_imm<0xFE>(pR_c17, pR_r2_k4, pR_r2_k5);
    uint32_t pR_r2_twoB = lop3_imm<0xE8>(pR_c17, pR_r2_k4, pR_r2_k5);
    uint32_t pR_r2_t1 = lop3_imm<0xF8>(pR_r2_twoA, pR_r2_anyA, pR_r2_anyB);
    uint32_t pR_r2_c0 = lop3_imm<0x3C>(pR_r2_v0, pR_c6, s2[0]);
    uint32_t pR_r2_p3 = lop3_imm<0xA8>(pR_r2_anyA, pR_r2_anyB, pR_r2_c0);
    uint32_t pR_r2_le2 = lop3_imm<0x01>(pR_r2_t1, pR_r2_twoB, pR_r2_p3);
    uint32_t pR_hit_2 = pR_r2_le2;
    uint32_t pR_c18 = lop3_imm<0x4D>(s2[0], s2[1], s2[2]);
    uint32_t pR_c19 = lop3_imm<0x96>(s2[3], s2[4], s2[5]);
    uint32_t pR_c20 = lop3_imm<0x71>(s2[3], s2[4], s2[5]);
    uint32_t pR_c21 = lop3_imm<0xB2>(s2[9], s2[10], s2[11]);
    uint32_t pR_r3_v0 = lop3_imm<0x96>(pR_c13, pR_c19, pR_c9);
    uint32_t pR_r3_k4 = lop3_imm<0xE8>(pR_c13, pR_c19, pR_c9);
    uint32_t pR_r3_k5 = lop3_imm<0xC0>(pR_r3_v0, pR_c11, s2[0]);
    uint32_t pR_r3_anyA = lop3_imm<0xFE>(pR_c18, pR_c20, pR_c10);
    uint32_t pR_r3_twoA = lop3_imm<0xE8>(pR_c18, pR_c20, pR_c10);
    uint32_t pR_r3_anyB = lop3_imm<0xFE>(pR_c21, pR_r3_k4, pR_r3_k5);
    uint32_t pR_r3_twoB = lop3_imm<0xE8>(pR_c21, pR_r3_k4, pR_r3_k5);
    uint32_t pR_r3_t1 = lop3_imm<0xF8>(pR_r3_twoA, pR_r3_anyA, pR_r3_anyB);
    uint32_t pR_r3_c0 = lop3_imm<0x3C>(pR_r3_v0, pR_c11, s2[0]);
    uint32_t pR_r3_p3 = lop3_imm<0xA8>(pR_r3_anyA, pR_r3_anyB, pR_r3_c0);
    uint32_t pR_r3_le2 = lop3_imm<0x01>(pR_r3_t1, pR_r3_twoB, pR_r3_p3);
    uint32_t pR_hit_3 = pR_r3_le2;
    uint32_t pR_c22 = lop3_imm<0x8E>(s2[0], s2[1], s2[2]);
    uint32_t pR_c23 = lop3_imm<0x2B>(s2[3], s2[4], s2[5]);
    uint32_t pR_c24 = lop3_imm<0x2B>(s2[6], s2[7], s2[8]);
    uint32_t pR_r4_v0 = lop3_imm<0x96>(pR_c0, pR_c19, pR_c9);
    uint32_t pR_r4_k4 = lop3_imm<0xE8>(pR_c0, pR_c19, pR_c9);
    uint32_t pR_r4_k5 = lop3_imm<0xC0>(pR_r4_v0, pR_c6, s2[0]);
    uint32_t pR_r4_anyA = lop3_imm<0xFE>(pR_c22, pR_c23, pR_c24);
    uint32_t pR_r4_twoA = lop3_imm<0xE8>(pR_c22, pR_c23, pR_c24);
    uint32_t pR_r4_anyB = lop3_imm<0xFE>(pR_c17, pR_r4_k4, pR_r4_k5);
    uint32_t pR_r4_twoB = lop3_imm<0xE8>(pR_c17, pR_r4_k4, pR_r4_k5);
    uint32_t pR_r4_t1 = lop3_imm<0xF8>(pR_r4_twoA, pR_r4_anyA, pR_r4_anyB);
    uint32_t pR_r4_c0 = lop3_imm<0x3C>(pR_r4_v0, pR_c6, s2[0]);
    uint32_t pR_r4_p3 = lop3_imm<0xA8>(pR_r4_anyA, pR_r4_anyB, pR_r4_c0);
    uint32_t pR_r4_le2 = lop3_imm<0x01>(pR_r4_t1, pR_r4_twoB, pR_r4_p3);
    uint32_t pR_hit_4 = pR_r4_le2;
    uint32_t pR_c25 = lop3_imm<0x71>(s2[0], s2[1], s2[2]);
    uint32_t pR_c26 = lop3_imm<0xD4>(s2[6], s2[7], s2[8]);
    uint32_t pR_c27 = lop3_imm<0x4D>(s2[9], s2[10], s2[11]);
    uint32_t pR_r5_v0 = lop3_imm<0x96>(pR_c13, pR_c19, pR_c4);
    uint32_t pR_r5_k4 = lop3_imm<0xE8>(pR_c13, pR_c19, pR_c4);
    uint32_t pR_r5_k5 = lop3_imm<0xC0>(pR_r5_v0, pR_c6, s2[0]);
    uint32_t pR_r5_anyA = lop3_imm<0xFE>(pR_c25, pR_c20, pR_c26);
    uint32_t pR_r5_twoA = lop3_imm<0xE8>(pR_c25, pR_c20, pR_c26);
    uint32_t pR_r5_anyB = lop3_imm<0xFE>(pR_c27, pR_r5_k4, pR_r5_k5);
    uint32_t pR_r5_twoB = lop3_imm<0xE8>(pR_c27, pR_r5_k4, pR_r5_k5);
    uint32_t pR_r5_t1 = lop3_imm<0xF8>(pR_r5_twoA, pR_r5_anyA, pR_r5_anyB);
    uint32_t pR_r5_c0 = lop3_imm<0x3C>(pR_r5_v0, pR_c6, s2[0]);
    uint32_t pR_r5_p3 = lop3_imm<0xA8>(pR_r5_anyA, pR_r5_anyB, pR_r5_c0);
    uint32_t pR_r5_le2 = lop3_imm<0x01>(pR_r5_t1, pR_r5_twoB, pR_r5_p3);
    uint32_t pR_hit_5 = pR_r5_le2;
    uint32_t pR_c28 = lop3_imm<0xB2>(s2[3], s2[4], s2[5]);
    uint32_t pR_c29 = lop3_imm<0x17>(s2[6], s2[7], s2[8]);
    uint32_t pR_c30 = lop3_imm<0xD4>(s2[9], s2[10], s2[11]);
    uint32_t pR_r6_v0 = lop3_imm<0x96>(pR_c13, pR_c2, pR_c4);
    uint32_t pR_r6_k4 = lop3_imm<0xE8>(pR_c13, pR_c2, pR_c4);
    uint32_t pR_r6_k5 = lop3_imm<0xC0>(pR_r6_v0, pR_c11, s2[0]);
    uint32_t pR_r6_anyA = lop3_imm<0xFE>(pR_c14, pR_c28, pR_c29);
    uint32_t pR_r6_twoA = lop3_imm<0xE8>(pR_c14, pR_c28, pR_c29);
    uint32_t pR_r6_anyB = lop3_imm<0xFE>(pR_c30, pR_r6_k4, pR_r6_k5);
    uint32_t pR_r6_twoB = lop3_imm<0xE8>(pR_c30, pR_r6_k4, pR_r6_k5);
    uint32_t pR_r6_t1 = lop3_imm<0xF8>(pR_r6_twoA, pR_r6_anyA, pR_r6_anyB);
    uint32_t pR_r6_c0 = lop3_imm<0x3C>(pR_r6_v0, pR_c11, s2[0]);
    uint32_t pR_r6_p3 = lop3_imm<0xA8>(pR_r6_anyA, pR_r6_anyB, pR_r6_c0);
    uint32_t pR_r6_le2 = lop3_imm<0x01>(pR_r6_t1, pR_r6_twoB, pR_r6_p3);
    uint32_t pR_hit_6 = pR_r6_le2;
    uint32_t pR_c31 = lop3_imm<0xB2>(s2[0], s2[1], s2[2]);
    uint32_t pR_c32 = lop3_imm<0x4D>(s2[3], s2[4], s2[5]);
    uint32_t pR_r7_v0 = lop3_imm<0x96>(pR_c0, pR_c19, pR_c9);
    uint32_t pR_r7_k4 = lop3_imm<0xE8>(pR_c0, pR_c19, pR_c9);
    uint32_t pR_r7_k5 = lop3_imm<0xC0>(pR_r7_v0, pR_c6, s2[0]);
    uint32_t pR_r7_anyA = lop3_imm<0xFE>(pR_c31, pR_c32, pR_c24);
    uint32_t pR_r7_twoA = lop3_imm<0xE8>(pR_c31, pR_c32, pR_c24);
    uint32_t pR_r7_anyB = lop3_imm<0xFE>(pR_c27, pR_r7_k4, pR_r7_k5);
    uint32_t pR_r7_twoB = lop3_imm<0xE8>(pR_c27, pR_r7_k4, pR_r7_k5);
    uint32_t pR_r7_t1 = lop3_imm<0xF8>(pR_r7_twoA, pR_r7_anyA, pR_r7_anyB);
    uint32_t pR_r7_c0 = lop3_imm<0x3C>(pR_r7_v0, pR_c6, s2[0]);
    uint32_t pR_r7_p3 = lop3_imm<0xA8>(pR_r7_anyA, pR_r7_anyB, pR_r7_c0);
    uint32_t pR_r7_le2 = lop3_imm<0x01>(pR_r7_t1, pR_r7_twoB, pR_r7_p3);
    uint32_t pR_hit_7 = pR_r7_le2;
    uint32_t pR_c33 = lop3_imm<0xB2>(s2[6], s2[7], s2[8]);
    uint32_t pR_c34 = lop3_imm<0x71>(s2[9], s2[10], s2[11]);
    uint32_t pR_r8_v0 = lop3_imm<0x96>(pR_c13, pR_c19, pR_c4);
    uint32_t pR_r8_k4 = lop3_imm<0xE8>(pR_c13, pR_c19, pR_c4);
    uint32_t pR_r8_k5 = lop3_imm<0xC0>(pR_r8_v0, pR_c6, s2[0]);
    uint32_t pR_r8_anyA = lop3_imm<0xFE>(pR_c25, pR_c23, pR_c33);
    uint32_t pR_r8_twoA = lop3_imm<0xE8>(pR_c25, pR_c23, pR_c33);
    uint32_t pR_r8_anyB = lop3_imm<0xFE>(pR_c34, pR_r8_k4, pR_r8_k5);
    uint32_t pR_r8_twoB = lop3_imm<0xE8>(pR_c34, pR_r8_k4, pR_r8_k5);
    uint32_t pR_r8_t1 = lop3_imm<0xF8>(pR_r8_twoA, pR_r8_anyA, pR_r8_anyB);
    uint32_t pR_r8_c0 = lop3_imm<0x3C>(pR_r8_v0, pR_c6, s2[0]);
    uint32_t pR_r8_p3 = lop3_imm<0xA8>(pR_r8_anyA, pR_r8_anyB, pR_r8_c0);
    uint32_t pR_r8_le2 = lop3_imm<0x01>(pR_r8_t1, pR_r8_twoB, pR_r8_p3);
    uint32_t pR_hit_8 = pR_r8_le2;
    uint32_t pR_c35 = lop3_imm<0xE8>(s2[0], s2[1], s2[2]);
    uint32_t pR_r9_v0 = lop3_imm<0x96>(pR_c13, pR_c2, pR_c9);
    uint32_t pR_r9_k4 = lop3_imm<0xE8>(pR_c13, pR_c2, pR_c9);
    uint32_t pR_r9_k5 = lop3_imm<0xC0>(pR_r9_v0, pR_c6, s2[0]);
    uint32_t pR_r9_anyA = lop3_imm<0xFE>(pR_c35, pR_c3, pR_c16);
    uint32_t pR_r9_twoA = lop3_imm<0xE8>(pR_c35, pR_c3, pR_c16);
    uint32_t pR_r9_anyB = lop3_imm<0xFE>(pR_c34, pR_r9_k4, pR_r9_k5);
    uint32_t pR_r9_twoB = lop3_imm<0xE8>(pR_c34, pR_r9_k4, pR_r9_k5);
    uint32_t pR_r9_t1 = lop3_imm<0xF8>(pR_r9_twoA, pR_r9_anyA, pR_r9_anyB);
    uint32_t pR_r9_c0 = lop3_imm<0x3C>(pR_r9_v0, pR_c6, s2[0]);
    uint32_t pR_r9_p3 = lop3_imm<0xA8>(pR_r9_anyA, pR_r9_anyB, pR_r9_c0);
    uint32_t pR_r9_le2 = lop3_imm<0x01>(pR_r9_t1, pR_r9_twoB, pR_r9_p3);
    uint32_t pR_hit_9 = pR_r9_le2;
    uint32_t pR_c36 = lop3_imm<0xE8>(s2[6], s2[7], s2[8]);
    uint32_t pR_c37 = lop3_imm<0x17>(s2[9], s2[10], s2[11]);
    uint32_t pR_r10_v0 = lop3_imm<0x96>(pR_c13, pR_c19, pR_c9);
    uint32_t pR_r10_k4 = lop3_imm<0xE8>(pR_c13, pR_c19, pR_c9);
    uint32_t pR_r10_k5 = lop3_imm<0xC0>(pR_r10_v0, pR_c11, s2[0]);
    uint32_t pR_r10_anyA = lop3_imm<0xFE>(pR_c18, pR_c32, pR_c36);
    uint32_t pR_r10_twoA = lop3_imm<0xE8>(pR_c18, pR_c32, pR_c36);
    uint32_t pR_r10_anyB = lop3_imm<0xFE>(pR_c37, pR_r10_k4, pR_r10_k5);
    uint32_t pR_r10_twoB = lop3_imm<0xE8>(pR_c37, pR_r10_k4, pR_r10_k5);
    uint32_t pR_r10_t1 = lop3_imm<0xF8>(pR_r10_twoA, pR_r10_anyA, pR_r10_anyB);
    uint32_t pR_r10_c0 = lop3_imm<0x3C>(pR_r10_v0, pR_c11, s2[0]);
    uint32_t pR_r10_p3 = lop3_imm<0xA8>(pR_r10_anyA, pR_r10_anyB, pR_r10_c0);
    uint32_t pR_r10_le2 = lop3_imm<0x01>(pR_r10_t1, pR_r10_twoB, pR_r10_p3);
    uint32_t pR_hit_10 = pR_r10_le2;
    uint32_t pR_c38 = lop3_imm<0xD4>(s2[0], s2[1], s2[2]);
    uint32_t pR_c39 = lop3_imm<0xE8>(s2[3], s2[4], s2[5]);
    uint32_t pR_r11_v0 = lop3_imm<0x96>(pR_c0, pR_c19, pR_c4);
    uint32_t pR_r11_k4 = lop3_imm<0xE8>(pR_c0, pR_c19, pR_c4);
    uint32_t pR_r11_k5 = lop3_imm<0xC0>(pR_r11_v0, pR_c11, s2[0]);
    uint32_t pR_r11_anyA = lop3_imm<0xFE>(pR_c38, pR_c39, pR_c29);
    uint32_t pR_r11_twoA = lop3_imm<0xE8>(pR_c38, pR_c39, pR_c29);
    uint32_t pR_r11_anyB = lop3_imm<0xFE>(pR_c37, pR_r11_k4, pR_r11_k5);
    uint32_t pR_r11_twoB = lop3_imm<0xE8>(pR_c37, pR_r11_k4, pR_r11_k5);
    uint32_t pR_r11_t1 = lop3_imm<0xF8>(pR_r11_twoA, pR_r11_anyA, pR_r11_anyB);
    uint32_t pR_r11_c0 = lop3_imm<0x3C>(pR_r11_v0, pR_c11, s2[0]);
    uint32_t pR_r11_p3 = lop3_imm<0xA8>(pR_r11_anyA, pR_r11_anyB, pR_r11_c0);
    uint32_t pR_r11_le2 = lop3_imm<0x01>(pR_r11_t1, pR_r11_twoB, pR_r11_p3);
    uint32_t pR_hit_11 = pR_r11_le2;
    uint32_t eL_0 = ml & s2[0];
    uint32_t eR_0 = mr & s1[0];
    uint32_t eL_1 = ml & s2[1];
    uint32_t eR_1 = mr & s1[1];
    uint32_t eL_2 = ml & s2[2];
    uint32_t eR_2 = mr & s1[2];
    uint32_t eL_3 = ml & s2[3];
    uint32_t eR_3 = mr & s1[3];
    uint32_t eL_4 = ml & s2[4];
    uint32_t eR_4 = mr & s1[4];
    uint32_t eL_5 = ml & s2[5];
    uint32_t eR_5 = mr & s1[5];
    uint32_t eL_6 = ml & s2[6];
    uint32_t eR_6 = mr & s1[6];
    uint32_t eL_7 = ml & s2[7];
    uint32_t eR_7 = mr & s1[7];
    uint32_t eL_8 = ml & s2[8];
    uint32_t eR_8 = mr & s1[8];
    uint32_t eL_9 = ml & s2[9];
    uint32_t eR_9 = mr & s1[9];
    uint32_t eL_10 = ml & s2[10];
    uint32_t eR_10 = mr & s1[10];
    uint32_t eL_11 = ml & s2[11];
    uint32_t eR_11 = mr & s1[11];
    eL_0 |= pL_hit_0;
    eR_0 = lop3_imm<0xF4>(eR_0, pL_hit_0, s1[0]);
    eR_1 = lop3_imm<0xF4>(eR_1, pL_hit_0, s1[1]);
    eR_2 = lop3_imm<0xF4>(eR_2, pL_hit_0, s1[2]);
    eR_3 = lop3_imm<0xF4>(eR_3, pL_hit_0, s1[3]);
    eR_4 = lop3_imm<0xF4>(eR_4, pL_hit_0, s1[4]);
    eR_5 = lop3_imm<0xF8>(eR_5, pL_hit_0, s1[5]);
    eR_6 = lop3_imm<0xF4>(eR_6, pL_hit_0, s1[6]);
    eR_7 = lop3_imm<0xF8>(eR_7, pL_hit_0, s1[7]);
    eR_8 = lop3_imm<0xF8>(eR_8, pL_hit_0, s1[8]);
    eR_9 = lop3_imm<0xF8>(eR_9, pL_hit_0, s1[9]);
    eR_10 = lop3_imm<0xF4>(eR_10, pL_hit_0, s1[10]);
    eR_11 = lop3_imm<0xF8>(eR_11, pL_hit_0, s1[11]);
    eL_1 |= pL_hit_1;
    eR_0 = lop3_imm<0xF4>(eR_0, pL_hit_1, s1[0]);
    eR_1 = lop3_imm<0xF4>(eR_1, pL_hit_1, s1[1]);
    eR_2 = lop3_imm<0xF4>(eR_2, pL_hit_1, s1[2]);
    eR_3 = lop3_imm<0xF8>(eR_3, pL_hit_1, s1[3]);
    eR_4 = lop3_imm<0xF8>(eR_4, pL_hit_1, s1[4]);
    eR_5 = lop3_imm<0xF4>(eR_5, pL_hit_1, s1[5]);
    eR_6 = lop3_imm<0xF4>(eR_6, pL_hit_1, s1[6]);
    eR_7 = lop3_imm<0xF4>(eR_7, pL_hit_1, s1[7]);
    eR_8 = lop3_imm<0xF4>(eR_8, pL_hit_1, s1[8]);
    eR_9 = lop3_imm<0xF8>(eR_9, pL_hit_1, s1[9]);
    eR_10 = lop3_imm<0xF8>(eR_10, pL_hit_1, s1[10]);
    eR_11 = lop3_imm<0xF8>(eR_11, pL_hit_1, s1[11]);
    eL_2 |= pL_hit_2;
    eR_0 = lop3_imm<0xF4>(eR_0, pL_hit_2, s1[0]);
    eR_1 = lop3_imm<0xF4>(eR_1, pL_hit_2, s1[1]);
    eR_2 = lop3_imm<0xF8>(eR_2, pL_hit_2, s1[2]);
    eR_3 = lop3_imm<0xF4>(eR_3, pL_hit_2, s1[3]);
    eR_4 = lop3_imm<0xF8>(eR_4, pL_hit_2, s1[4]);
    eR_5 = lop3_imm<0xF4>(eR_5, pL_hit_2, s1[5]);
    eR_6 = lop3_imm<0xF8>(eR_6, pL_hit_2, s1[6]);
    eR_7 = lop3_imm<0xF8>(eR_7, pL_hit_2, s1[7]);
    eR_8 = lop3_imm<0xF4>(eR_8, pL_hit_2, s1[8]);
    eR_9 = lop3_imm<0xF8>(eR_9, pL_hit_2, s1[9]);
    eR_10 = lop3_imm<0xF4>(eR_10, pL_hit_2, s1[10]);
    eR_11 = lop3_imm<0xF4>(eR_11, pL_hit_2, s1[11]);
    eL_3 |= pL_hit_3;
    eR_0 = lop3_imm<0xF4>(eR_0, pL_hit_3, s1[0]);
    eR_1 = lop3_imm<0xF4>(eR_1, pL_hit_3, s1[1]);
    eR_2 = lop3_imm<0xF8>(eR_2, pL_hit_3, s1[2]);
    eR_3 = lop3_imm<0xF8>(eR_3, pL_hit_3, s1[3]);
    eR_4 = lop3_imm<0xF4>(eR_4, pL_hit_3, s1[4]);
    eR_5 = lop3_imm<0xF8>(eR_5, pL_hit_3, s1[5]);
    eR_6 = lop3_imm<0xF8>(eR_6, pL_hit_3, s1[6]);
    eR_7 = lop3_imm<0xF4>(eR_7, pL_hit_3, s1[7]);
    eR_8 = lop3_imm<0xF4>(eR_8, pL_hit_3, s1[8]);
    eR_9 = lop3_imm<0xF4>(eR_9, pL_hit_3, s1[9]);
    eR_10 = lop3_imm<0xF4>(eR_10, pL_hit_3, s1[10]);
    eR_11 = lop3_imm<0xF8>(eR_11, pL_hit_3, s1[11]);
    eL_4 |= pL_hit_4;
    eR_0 = lop3_imm<0xF4>(eR_0, pL_hit_4, s1[0]);
    eR_1 = lop3_imm<0xF8>(eR_1, pL_hit_4, s1[1]);
    eR_2 = lop3_imm<0xF8>(eR_2, pL_hit_4, s1[2]);
    eR_3 = lop3_imm<0xF4>(eR_3, pL_hit_4, s1[3]);
    eR_4 = lop3_imm<0xF4>(eR_4, pL_hit_4, s1[4]);
    eR_5 = lop3_imm<0xF4>(eR_5, pL_hit_4, s1[5]);
    eR_6 = lop3_imm<0xF4>(eR_6, pL_hit_4, s1[6]);
    eR_7 = lop3_imm<0xF8>(eR_7, pL_hit_4, s1[7]);
    eR_8 = lop3_imm<0xF4>(eR_8, pL_hit_4, s1[8]);
    eR_9 = lop3_imm<0xF4>(eR_9, pL_hit_4, s1[9]);
    eR_10 = lop3_imm<0xF8>(eR_10, pL_hit_4, s1[10]);
    eR_11 = lop3_imm<0xF8>(eR_11, pL_hit_4, s1[11]);
    eL_5 |= pL_hit_5;
    eR_0 = lop3_imm<0xF4>(eR_0, pL_hit_5, s1[0]);
    eR_1 = lop3_imm<0xF8>(eR_1, pL_hit_5, s1[1]);
    eR_2 = lop3_imm<0xF4>(eR_2, pL_hit_5, s1[2]);
    eR_3 = lop3_imm<0xF4>(eR_3, pL_hit_5, s1[3]);
    eR_4 = lop3_imm<0xF8>(eR_4, pL_hit_5, s1[4]);
    eR_5 = lop3_imm<0xF4>(eR_5, pL_hit_5, s1[5]);
    eR_6 = lop3_imm<0xF8>(eR_6, pL_hit_5, s1[6]);
    eR_7 = lop3_imm<0xF4>(eR_7, pL_hit_5, s1[7]);
    eR_8 = lop3_imm<0xF8>(eR_8, pL_hit_5, s1[8]);
    eR_9 = lop3_imm<0xF4>(eR_9, pL_hit_5, s1[9]);
    eR_10 = lop3_imm<0xF4>(eR_10, pL_hit_5, s1[10]);
    eR_11 = lop3_imm<0xF8>(eR_11, pL_hit_5, s1[11]);
    eL_6 |= pL_hit_6;
    eR_0 = lop3_imm<0xF4>(eR_0, pL_hit_6, s1[0]);
    eR_1 = lop3_imm<0xF8>(eR_1, pL_hit_6, s1[1]);
    eR_2 = lop3_imm<0xF4>(eR_2, pL_hit_6, s1[2]);
    eR_3 = lop3_imm<0xF8>(eR_3, pL_hit_6, s1[3]);
    eR_4 = lop3_imm<0xF4>(eR_4, pL_hit_6, s1[4]);
    eR_5 = lop3_imm<0xF8>(eR_5, pL_hit_6, s1[5]);
    eR_6 = lop3_imm<0xF4>(eR_6, pL_hit_6, s1[6]);
    eR_7 = lop3_imm<0xF4>(eR_7, pL_hit_6, s1[7]);
    eR_8 = lop3_imm<0xF8>(eR_8, pL_hit_6, s1[8]);
    eR_9 = lop3_imm<0xF4>(eR_9, pL_hit_6, s1[9]);
    eR_10 = lop3_imm<0xF8>(eR_10, pL_hit_6, s1[10]);
    eR_11 = lop3_imm<0xF4>(eR_11, pL_hit_6, s1[11]);
    eL_7 |= pL_hit_7;
    eR_0 = lop3_imm<0xF8>(eR_0, pL_hit_7, s1[0]);
    eR_1 = lop3_imm<0xF4>(eR_1, pL_hit_7, s1[1]);
    eR_2 = lop3_imm<0xF8>(eR_2, pL_hit_7, s1[2]);
    eR_3 = lop3_imm<0xF4>(eR_3, pL_hit_7, s1[3]);
    eR_4 = lop3_imm<0xF4>(eR_4, pL_hit_7, s1[4]);
    eR_5 = lop3_imm<0xF8>(eR_5, pL_hit_7, s1[5]);
    eR_6 = lop3_imm<0xF4>(eR_6, pL_hit_7, s1[6]);
    eR_7 = lop3_imm<0xF4>(eR_7, pL_hit_7, s1[7]);
    eR_8 = lop3_imm<0xF4>(eR_8, pL_hit_7, s1[8]);
    eR_9 = lop3_imm<0xF8>(eR_9, pL_hit_7, s1[9]);
    eR_10 = lop3_imm<0xF8>(eR_10, pL_hit_7, s1[10]);
    eR_11 = lop3_imm<0xF4>(eR_11, pL_hit_7, s1[11]);
    eL_8 |= pL_hit_8;
    eR_0 = lop3_imm<0xF8>(eR_0, pL_hit_8, s1[0]);
    eR_1 = lop3_imm<0xF4>(eR_1, pL_hit_8, s1[1]);
    eR_2 = lop3_imm<0xF4>(eR_2, pL_hit_8, s1[2]);
    eR_3 = lop3_imm<0xF4>(eR_3, pL_hit_8, s1[3]);
    eR_4 = lop3_imm<0xF8>(eR_4, pL_hit_8, s1[4]);
    eR_5 = lop3_imm<0xF4>(eR_5, pL_hit_8, s1[5]);
    eR_6 = lop3_imm<0xF4>(eR_6, pL_hit_8, s1[6]);
    eR_7 = lop3_imm<0xF8>(eR_7, pL_hit_8, s1[7]);
    eR_8 = lop3_imm<0xF8>(eR_8, pL_hit_8, s1[8]);
    eR_9 = lop3_imm<0xF4>(eR_9, pL_hit_8, s1[9]);
    eR_10 = lop3_imm<0xF8>(eR_10, pL_hit_8, s1[10]);
    eR_11 = lop3_imm<0xF4>(eR_11, pL_hit_8, s1[11]);
    eL_9 |= pL_hit_9;
    eR_0 = lop3_imm<0xF8>(eR_0, pL_hit_9, s1[0]);
    eR_1 = lop3_imm<0xF4>(eR_1, pL_hit_9, s1[1]);
    eR_2 = lop3_imm<0xF4>(eR_2, pL_hit_9, s1[2]);
    eR_3 = lop3_imm<0xF8>(eR_3, pL_hit_9, s1[3]);
    eR_4 = lop3_imm<0xF4>(eR_4, pL_hit_9, s1[4]);
    eR_5 = lop3_imm<0xF4>(eR_5, pL_hit_9, s1[5]);
    eR_6 = lop3_imm<0xF8>(eR_6, pL_hit_9, s1[6]);
    eR_7 = lop3_imm<0xF4>(eR_7, pL_hit_9, s1[7]);
    eR_8 = lop3_imm<0xF8>(eR_8, pL_hit_9, s1[8]);
    eR_9 = lop3_imm<0xF8>(eR_9, pL_hit_9, s1[9]);
    eR_10 = lop3_imm<0xF4>(eR_10, pL_hit_9, s1[10]);
    eR_11 = lop3_imm<0xF4>(eR_11, pL_hit_9, s1[11]);
    eL_10 |= pL_hit_10;
    eR_0 = lop3_imm<0xF8>(eR_0, pL_hit_10, s1[0]);
    eR_1 = lop3_imm<0xF8>(eR_1, pL_hit_10, s1[1]);
    eR_2 = lop3_imm<0xF4>(eR_2, pL_hit_10, s1[2]);
    eR_3 = lop3_imm<0xF4>(eR_3, pL_hit_10, s1[3]);
    eR_4 = lop3_imm<0xF4>(eR_4, pL_hit_10, s1[4]);
    eR_5 = lop3_imm<0xF8>(eR_5, pL_hit_10, s1[5]);
    eR_6 = lop3_imm<0xF8>(eR_6, pL_hit_10, s1[6]);
    eR_7 = lop3_imm<0xF8>(eR_7, pL_hit_10, s1[7]);
    eR_8 = lop3_imm<0xF4>(eR_8, pL_hit_10, s1[8]);
    eR_9 = lop3_imm<0xF4>(eR_9, pL_hit_10, s1[9]);
    eR_10 = lop3_imm<0xF4>(eR_10, pL_hit_10, s1[10]);
    eR_11 = lop3_imm<0xF4>(eR_11, pL_hit_10, s1[11]);
    eL_11 |= pL_hit_11;
    eR_0 = lop3_imm<0xF8>(eR_0, pL_hit_11, s1[0]);
    eR_1 = lop3_imm<0xF8>(eR_1, pL_hit_11, s1[1]);
    eR_2 = lop3_imm<0xF8>(eR_2, pL_hit_11, s1[2]);
    eR_3 = lop3_imm<0xF8>(eR_3, pL_hit_11, s1[3]);
    eR_4 = lop3_imm<0xF8>(eR_4, pL_hit_11, s1[4]);
    eR_5 = lop3_imm<0xF4>(eR_5, pL_hit_11, s1[5]);
    eR_6 = lop3_imm<0xF4>(eR_6, pL_hit_11, s1[6]);
    eR_7 = lop3_imm<0xF4>(eR_7, pL_hit_11, s1[7]);
    eR_8 = lop3_imm<0xF4>(eR_8, pL_hit_11, s1[8]);
    eR_9 = lop3_imm<0xF4>(eR_9, pL_hit_11, s1[9]);
    eR_10 = lop3_imm<0xF4>(eR_10, pL_hit_11, s1[10]);
    eR_11 = lop3_imm<0xF4>(eR_11, pL_hit_11, s1[11]);
    eR_0 |= pR_hit_0;
    eL_0 = lop3_imm<0xF4>(eL_0, pR_hit_0, s2[0]);
    eL_1 = lop3_imm<0xF4>(eL_1, pR_hit_0, s2[1]);
    eL_2 = lop3_imm<0xF4>(eL_2, pR_hit_0, s2[2]);
    eL_3 = lop3_imm<0xF4>(eL_3, pR_hit_0, s2[3]);
    eL_4 = lop3_imm<0xF4>(eL_4, pR_hit_0, s2[4]);
    eL_5 = lop3_imm<0xF4>(eL_5, pR_hit_0, s2[5]);
    eL_6 = lop3_imm<0xF4>(eL_6, pR_hit_0, s2[6]);
    eL_7 = lop3_imm<0xF8>(eL_7, pR_hit_0, s2[7]);
    eL_8 = lop3_imm<0xF8>(eL_8, pR_hit_0, s2[8]);
    eL_9 = lop3_imm<0xF8>(eL_9, pR_hit_0, s2[9]);
    eL_10 = lop3_imm<0xF8>(eL_10, pR_hit_0, s2[10]);
    eL_11 = lop3_imm<0xF8>(eL_11, pR_hit_0, s2[11]);
    eR_1 |= pR_hit_1;
    eL_0 = lop3_imm<0xF4>(eL_0, pR_hit_1, s2[0]);
    eL_1 = lop3_imm<0xF4>(eL_1, pR_hit_1, s2[1]);
    eL_2 = lop3_imm<0xF4>(eL_2, pR_hit_1, s2[2]);
    eL_3 = lop3_imm<0xF4>(eL_3, pR_hit_1, s2[3]);
    eL_4 = lop3_imm<0xF8>(eL_4, pR_hit_1, s2[4]);
    eL_5 = lop3_imm<0xF8>(eL_5, pR_hit_1, s2[5]);
    eL_6 = lop3_imm<0xF8>(eL_6, pR_hit_1, s2[6]);
    eL_7 = lop3_imm<0xF4>(eL_7, pR_hit_1, s2[7]);
    eL_8 = lop3_imm<0xF4>(eL_8, pR_hit_1, s2[8]);
    eL_9 = lop3_imm<0xF4>(eL_9, pR_hit_1, s2[9]);
    eL_10 = lop3_imm<0xF8>(eL_10, pR_hit_1, s2[10]);
    eL_11 = lop3_imm<0xF8>(eL_11, pR_hit_1, s2[11]);
    eR_2 |= pR_hit_2;
    eL_0 = lop3_imm<0xF4>(eL_0, pR_hit_2, s2[0]);
    eL_1 = lop3_imm<0xF4>(eL_1, pR_hit_2, s2[1]);
    eL_2 = lop3_imm<0xF8>(eL_2, pR_hit_2, s2[2]);
    eL_3 = lop3_imm<0xF8>(eL_3, pR_hit_2, s2[3]);
    eL_4 = lop3_imm<0xF8>(eL_4, pR_hit_2, s2[4]);
    eL_5 = lop3_imm<0xF4>(eL_5, pR_hit_2, s2[5]);
    eL_6 = lop3_imm<0xF4>(eL_6, pR_hit_2, s2[6]);
    eL_7 = lop3_imm<0xF8>(eL_7, pR_hit_2, s2[7]);
    eL_8 = lop3_imm<0xF4>(eL_8, pR_hit_2, s2[8]);
    eL_9 = lop3_imm<0xF4>(eL_9, pR_hit_2, s2[9]);
    eL_10 = lop3_imm<0xF4>(eL_10, pR_hit_2, s2[10]);
    eL_11 = lop3_imm<0xF8>(eL_11, pR_hit_2, s2[11]);
    eR_3 |= pR_hit_3;
    eL_0 = lop3_imm<0xF4>(eL_0, pR_hit_3, s2[0]);
    eL_1 = lop3_imm<0xF8>(eL_1, pR_hit_3, s2[1]);
    eL_2 = lop3_imm<0xF4>(eL_2, pR_hit_3, s2[2]);
    eL_3 = lop3_imm<0xF8>(eL_3, pR_hit_3, s2[3]);
    eL_4 = lop3_imm<0xF4>(eL_4, pR_hit_3, s2[4]);
    eL_5 = lop3_imm<0xF4>(eL_5, pR_hit_3, s2[5]);
    eL_6 = lop3_imm<0xF8>(eL_6, pR_hit_3, s2[6]);
    eL_7 = lop3_imm<0xF4>(eL_7, pR_hit_3, s2[7]);
    eL_8 = lop3_imm<0xF4>(eL_8, pR_hit_3, s2[8]);
    eL_9 = lop3_imm<0xF8>(eL_9, pR_hit_3, s2[9]);
    eL_10 = lop3_imm<0xF4>(eL_10, pR_hit_3, s2[10]);
    eL_11 = lop3_imm<0xF8>(eL_11, pR_hit_3, s2[11]);
    eR_4 |= pR_hit_4;
    eL_0 = lop3_imm<0xF4>(eL_0, pR_hit_4, s2[0]);
    eL_1 = lop3_imm<0xF8>(eL_1, pR_hit_4, s2[1]);
    eL_2 = lop3_imm<0xF8>(eL_2, pR_hit_4, s2[2]);
    eL_3 = lop3_imm<0xF4>(eL_3, pR_hit_4, s2[3]);
    eL_4 = lop3_imm<0xF4>(eL_4, pR_hit_4, s2[4]);
    eL_5 = lop3_imm<0xF8>(eL_5, pR_hit_4, s2[5]);
    eL_6 = lop3_imm<0xF4>(eL_6, pR_hit_4, s2[6]);
    eL_7 = lop3_imm<0xF4>(eL_7, pR_hit_4, s2[7]);
    eL_8 = lop3_imm<0xF8>(eL_8, pR_hit_4, s2[8]);
    eL_9 = lop3_imm<0xF4>(eL_9, pR_hit_4, s2[9]);
    eL_10 = lop3_imm<0xF4>(eL_10, pR_hit_4, s2[10]);
    eL_11 = lop3_imm<0xF8>(eL_11, pR_hit_4, s2[11]);
    eR_5 |= pR_hit_5;
    eL_0 = lop3_imm<0xF8>(eL_0, pR_hit_5, s2[0]);
    eL_1 = lop3_imm<0xF4>(eL_1, pR_hit_5, s2[1]);
    eL_2 = lop3_imm<0xF4>(eL_2, pR_hit_5, s2[2]);
    eL_3 = lop3_imm<0xF8>(eL_3, pR_hit_5, s2[3]);
    eL_4 = lop3_imm<0xF4>(eL_4, pR_hit_5, s2[4]);
    eL_5 = lop3_imm<0xF4>(eL_5, pR_hit_5, s2[5]);
    eL_6 = lop3_imm<0xF8>(eL_6, pR_hit_5, s2[6]);
    eL_7 = lop3_imm<0xF8>(eL_7, pR_hit_5, s2[7]);
    eL_8 = lop3_imm<0xF4>(eL_8, pR_hit_5, s2[8]);
    eL_9 = lop3_imm<0xF4>(eL_9, pR_hit_5, s2[9]);
    eL_10 = lop3_imm<0xF8>(eL_10, pR_hit_5, s2[10]);
    eL_11 = lop3_imm<0xF4>(eL_11, pR_hit_5, s2[11]);
    eR_6 |= pR_hit_6;
    eL_0 = lop3_imm<0xF4>(eL_0, pR_hit_6, s2[0]);
    eL_1 = lop3_imm<0xF4>(eL_1, pR_hit_6, s2[1]);
    eL_2 = lop3_imm<0xF8>(eL_2, pR_hit_6, s2[2]);
    eL_3 = lop3_imm<0xF8>(eL_3, pR_hit_6, s2[3]);
    eL_4 = lop3_imm<0xF4>(eL_4, pR_hit_6, s2[4]);
    eL_5 = lop3_imm<0xF8>(eL_5, pR_hit_6, s2[5]);
    eL_6 = lop3_imm<0xF4>(eL_6, pR_hit_6, s2[6]);
    eL_7 = lop3_imm<0xF4>(eL_7, pR_hit_6, s2[7]);
    eL_8 = lop3_imm<0xF4>(eL_8, pR_hit_6, s2[8]);
    eL_9 = lop3_imm<0xF8>(eL_9, pR_hit_6, s2[9]);
    eL_10 = lop3_imm<0xF8>(eL_10, pR_hit_6, s2[10]);
    eL_11 = lop3_imm<0xF4>(eL_11, pR_hit_6, s2[11]);
    eR_7 |= pR_hit_7;
    eL_0 = lop3_imm<0xF8>(eL_0, pR_hit_7, s2[0]);
    eL_1 = lop3_imm<0xF4>(eL_1, pR_hit_7, s2[1]);
    eL_2 = lop3_imm<0xF8>(eL_2, pR_hit_7, s2[2]);
    eL_3 = lop3_imm<0xF4>(eL_3, pR_hit_7, s2[3]);
    eL_4 = lop3_imm<0xF8>(eL_4, pR_hit_7, s2[4]);
    eL_5 = lop3_imm<0xF4>(eL_5, pR_hit_7, s2[5]);
    eL_6 = lop3_imm<0xF4>(eL_6, pR_hit_7, s2[6]);
    eL_7 = lop3_imm<0xF4>(eL_7, pR_hit_7, s2[7]);
    eL_8 = lop3_imm<0xF8>(eL_8, pR_hit_7, s2[8]);
    eL_9 = lop3_imm<0xF4>(eL_9, pR_hit_7, s2[9]);
    eL_10 = lop3_imm<0xF8>(eL_10, pR_hit_7, s2[10]);
    eL_11 = lop3_imm<0xF4>(eL_11, pR_hit_7, s2[11]);
    eR_8 |= pR_hit_8;
    eL_0 = lop3_imm<0xF8>(eL_0, pR_hit_8, s2[0]);
    eL_1 = lop3_imm<0xF4>(eL_1, pR_hit_8, s2[1]);
    eL_2 = lop3_imm<0xF4>(eL_2, pR_hit_8, s2[2]);
    eL_3 = lop3_imm<0xF4>(eL_3, pR_hit_8, s2[3]);
    eL_4 = lop3_imm<0xF4>(eL_4, pR_hit_8, s2[4]);
    eL_5 = lop3_imm<0xF8>(eL_5, pR_hit_8, s2[5]);
    eL_6 = lop3_imm<0xF8>(eL_6, pR_hit_8, s2[6]);
    eL_7 = lop3_imm<0xF4>(eL_7, pR_hit_8, s2[7]);
    eL_8 = lop3_imm<0xF8>(eL_8, pR_hit_8, s2[8]);
    eL_9 = lop3_imm<0xF8>(eL_9, pR_hit_8, s2[9]);
    eL_10 = lop3_imm<0xF4>(eL_10, pR_hit_8, s2[10]);
    eL_11 = lop3_imm<0xF4>(eL_11, pR_hit_8, s2[11]);
    eR_9 |= pR_hit_9;
    eL_0 = lop3_imm<0xF8>(eL_0, pR_hit_9, s2[0]);
    eL_1 = lop3_imm<0xF8>(eL_1, pR_hit_9, s2[1]);
    eL_2 = lop3_imm<0xF8>(eL_2, pR_hit_9, s2[2]);
    eL_3 = lop3_imm<0xF4>(eL_3, pR_hit_9, s2[3]);
    eL_4 = lop3_imm<0xF4>(eL_4, pR_hit_9, s2[4]);
    eL_5 = lop3_imm<0xF4>(eL_5, pR_hit_9, s2[5]);
    eL_6 = lop3_imm<0xF4>(eL_6, pR_hit_9, s2[6]);
    eL_7 = lop3_imm<0xF8>(eL_7, pR_hit_9, s2[7]);
    eL_8 = lop3_imm<0xF4>(eL_8, pR_hit_9, s2[8]);
    eL_9 = lop3_imm<0xF8>(eL_9, pR_hit_9, s2[9]);
    eL_10 = lop3_imm<0xF4>(eL_10, pR_hit_9, s2[10]);
    eL_11 = lop3_imm<0xF4>(eL_11, pR_hit_9, s2[11]);
    eR_10 |= pR_hit_10;
    eL_0 = lop3_imm<0xF4>(eL_0, pR_hit_10, s2[0]);
    eL_1 = lop3_imm<0xF8>(eL_1, pR_hit_10, s2[1]);
    eL_2 = lop3_imm<0xF4>(eL_2, pR_hit_10, s2[2]);
    eL_3 = lop3_imm<0xF4>(eL_3, pR_hit_10, s2[3]);
    eL_4 = lop3_imm<0xF8>(eL_4, pR_hit_10, s2[4]);
    eL_5 = lop3_imm<0xF4>(eL_5, pR_hit_10, s2[5]);
    eL_6 = lop3_imm<0xF8>(eL_6, pR_hit_10, s2[6]);
    eL_7 = lop3_imm<0xF8>(eL_7, pR_hit_10, s2[7]);
    eL_8 = lop3_imm<0xF8>(eL_8, pR_hit_10, s2[8]);
    eL_9 = lop3_imm<0xF4>(eL_9, pR_hit_10, s2[9]);
    eL_10 = lop3_imm<0xF4>(eL_10, pR_hit_10, s2[10]);
    eL_11 = lop3_imm<0xF4>(eL_11, pR_hit_10, s2[11]);
    eR_11 |= pR_hit_11;
    eL_0 = lop3_imm<0xF8>(eL_0, pR_hit_11, s2[0]);
    eL_1 = lop3_imm<0xF8>(eL_1, pR_hit_11, s2[1]);
    eL_2 = lop3_imm<0xF4>(eL_2, pR_hit_11, s2[2]);
    eL_3 = lop3_imm<0xF8>(eL_3, pR_hit_11, s2[3]);
    eL_4 = lop3_imm<0xF8>(eL_4, pR_hit_11, s2[4]);
    eL_5 = lop3_imm<0xF8>(eL_5, pR_hit_11, s2[5]);
    eL_6 = lop3_imm<0xF4>(eL_6, pR_hit_11, s2[6]);
    eL_7 = lop3_imm<0xF4>(eL_7, pR_hit_11, s2[7]);
    eL_8 = lop3_imm<0xF4>(eL_8, pR_hit_11, s2[8]);
    eL_9 = lop3_imm<0xF4>(eL_9, pR_hit_11, s2[9]);
    eL_10 = lop3_imm<0xF4>(eL_10, pR_hit_11, s2[10]);
    eL_11 = lop3_imm<0xF4>(eL_11, pR_hit_11, s2[11]);
    uint32_t ah_0 = lop3_imm<0xFE>(mr, ml, pL_hit_0);
    uint32_t ah_1 = lop3_imm<0xFE>(pL_hit_1, pL_hit_2, pL_hit_3);
    uint32_t ah_2 = lop3_imm<0xFE>(pL_hit_4, pL_hit_5, pL_hit_6);
    uint32_t ah_3 = lop3_imm<0xFE>(pL_hit_7, pL_hit_8, pL_hit_9);
    uint32_t ah_4 = lop3_imm<0xFE>(pL_hit_10, pL_hit_11, pR_hit_0);
    uint32_t ah_5 = lop3_imm<0xFE>(pR_hit_1, pR_hit_2, pR_hit_3);
    uint32_t ah_6 = lop3_imm<0xFE>(pR_hit_4, pR_hit_5, pR_hit_6);
    uint32_t ah_7 = lop3_imm<0xFE>(pR_hit_7, pR_hit_8, pR_hit_9);
    uint32_t ah_8 = pR_hit_10 | pR_hit_11;
    uint32_t ah_9 = lop3_imm<0xFE>(ah_0, ah_1, ah_2);
    uint32_t ah_10 = lop3_imm<0xFE>(ah_3, ah_4, ah_5);
    uint32_t ah_11 = lop3_imm<0xFE>(ah_6, ah_7, ah_8);
    uint32_t ah_12 = lop3_imm<0xFE>(ah_9, ah_10, ah_11);
    *wt4_mask_out = ~ah_12;
    c_out[0] = r[0] ^ eL_0;
    c_out[12] = r[12] ^ eR_0;
    c_out[1] = r[1] ^ eL_1;
    c_out[13] = r[13] ^ eR_1;
    c_out[2] = r[2] ^ eL_2;
    c_out[14] = r[14] ^ eR_2;
    c_out[3] = r[3] ^ eL_3;
    c_out[15] = r[15] ^ eR_3;
    c_out[4] = r[4] ^ eL_4;
    c_out[16] = r[16] ^ eR_4;
    c_out[5] = r[5] ^ eL_5;
    c_out[17] = r[17] ^ eR_5;
    c_out[6] = r[6] ^ eL_6;
    c_out[18] = r[18] ^ eR_6;
    c_out[7] = r[7] ^ eL_7;
    c_out[19] = r[19] ^ eR_7;
    c_out[8] = r[8] ^ eL_8;
    c_out[20] = r[20] ^ eR_8;
    c_out[9] = r[9] ^ eL_9;
    c_out[21] = r[21] ^ eR_9;
    c_out[10] = r[10] ^ eL_10;
    c_out[22] = r[22] ^ eR_10;
    c_out[11] = r[11] ^ eL_11;
    c_out[23] = r[23] ^ eR_11;
}

extern "C" __global__ void k2_bdd_lop3_stream(
    const uint32_t* in_soa, uint32_t* out_soa, uint32_t* wt4_out, uint32_t n_blocks)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t r[24], c[24], w4 = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) r[i] = in_soa[i * n_blocks + tid];
    g24_bdd_lop3_32x(r, c, &w4);
    #pragma unroll
    for (int i = 0; i < 24; ++i) out_soa[i * n_blocks + tid] = c[i];
    wt4_out[tid] = w4;
}

extern "C" __global__ void k2_bdd_lop3_peak(uint32_t* sink, uint32_t n_threads, uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t r[24], c[24], w4 = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) r[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x27D4EB2Du;
    uint32_t w4_acc = 0u;
    for (uint32_t it = 0; it < iters; ++it) {
        g24_bdd_lop3_32x(r, c, &w4);
        w4_acc ^= w4;
        #pragma unroll
        for (int i = 0; i < 24; ++i) r[i] = c[(i + 1) % 24] ^ (it + 1u);
    }
    uint32_t acc = w4_acc;
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc ^= r[i];
    sink[tid] = acc;
}

// K2-B: 16 KiB Shared-Memory Syndrome-LUT GPU BDD (1 cw/thread, packed uint32_t words)
__constant__ uint32_t C_SYN_ROWS[12] = { 0x00107Fu, 0x00238Fu, 0x004763u, 0x0085B5u, 0x0106D9u, 0x020B36u, 0x0409D3u, 0x080AEAu, 0x100C9Eu, 0x200D78u, 0x400E2Du, 0x800FC4u };
__constant__ uint32_t C_COL_L[12] = { 0x45Fu, 0x1E7u, 0xD2Bu, 0x793u, 0x379u, 0x6ADu, 0xAD5u, 0x9DAu, 0xA6Eu, 0xCB6u, 0xF1Cu, 0xFE0u };

__device__ __forceinline__ uint32_t g24_syn_packed(uint32_t w) {
    // Fast 12-bit syndrome via hardware __popc (or byte table); 12-bit right half XORs directly!
    uint32_t s = (w >> 12) & 0xFFFu;
    uint32_t lo = w & 0xFFFu;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        if ((lo >> i) & 1u) s ^= C_COL_L[i];
    }
    return s;
}

// Even faster branchless 12-bit syndrome via 256-entry + 16-entry shared-mem byte tables (ZERO branches!)
extern "C" __global__ void k2_bdd_smem_lut_stream(
    const uint32_t* __restrict__ in_words,
    uint32_t* __restrict__ out_words,
    const uint32_t* __restrict__ syn_lut_4096,
    const uint16_t* __restrict__ byte0_syn_256,
    const uint16_t* __restrict__ nib1_syn_16,
    uint32_t n_words)
{
    __shared__ uint32_t s_lut[4096];
    __shared__ uint16_t s_b0[256];
    __shared__ uint16_t s_n1[16];
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) s_lut[i] = syn_lut_4096[i];
    if (threadIdx.x < 256) s_b0[threadIdx.x] = byte0_syn_256[threadIdx.x];
    if (threadIdx.x < 16)  s_n1[threadIdx.x] = nib1_syn_16[threadIdx.x];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t n_vec4 = n_words >> 2;
    const uint4* in4 = reinterpret_cast<const uint4*>(in_words);
    uint4* out4 = reinterpret_cast<uint4*>(out_words);
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < n_vec4; tid += stride) {
        uint4 v = in4[tid];
        uint32_t s0 = s_b0[v.x & 0xFFu] ^ s_n1[(v.x >> 8) & 0xFu] ^ ((v.x >> 12) & 0xFFFu);
        uint32_t e0 = s_lut[s0];
        uint32_t s1 = s_b0[v.y & 0xFFu] ^ s_n1[(v.y >> 8) & 0xFu] ^ ((v.y >> 12) & 0xFFFu);
        uint32_t e1 = s_lut[s1];
        uint32_t s2 = s_b0[v.z & 0xFFu] ^ s_n1[(v.z >> 8) & 0xFu] ^ ((v.z >> 12) & 0xFFFu);
        uint32_t e2 = s_lut[s2];
        uint32_t s3 = s_b0[v.w & 0xFFu] ^ s_n1[(v.w >> 8) & 0xFu] ^ ((v.w >> 12) & 0xFFFu);
        uint32_t e3 = s_lut[s3];
        uint4 r;
        r.x = ((v.x ^ (e0 & 0xFFFFFFu)) & 0xFFFFFFu) | ((e0 >> 24) << 24);
        r.y = ((v.y ^ (e1 & 0xFFFFFFu)) & 0xFFFFFFu) | ((e1 >> 24) << 24);
        r.z = ((v.z ^ (e2 & 0xFFFFFFu)) & 0xFFFFFFu) | ((e2 >> 24) << 24);
        r.w = ((v.w ^ (e3 & 0xFFFFFFu)) & 0xFFFFFFu) | ((e3 >> 24) << 24);
        out4[tid] = r;
    }
}

extern "C" __global__ void k2_bdd_smem_lut_peak(
    uint32_t* __restrict__ sink,
    const uint32_t* __restrict__ syn_lut_4096,
    const uint16_t* __restrict__ byte0_syn_256,
    const uint16_t* __restrict__ nib1_syn_16,
    uint32_t n_threads,
    uint32_t iters)
{
    __shared__ uint32_t s_lut[4096];
    __shared__ uint16_t s_b0[256];
    __shared__ uint16_t s_n1[16];
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) s_lut[i] = syn_lut_4096[i];
    if (threadIdx.x < 256) s_b0[threadIdx.x] = byte0_syn_256[threadIdx.x];
    if (threadIdx.x < 16)  s_n1[threadIdx.x] = nib1_syn_16[threadIdx.x];
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t w = (tid * 0x9E3779B9u + 0x1234567u) & 0xFFFFFFu;
    uint32_t acc = 0u;
    for (uint32_t it = 0; it < iters; ++it) {
        uint32_t s = s_b0[w & 0xFFu] ^ s_n1[(w >> 8) & 0xFu] ^ ((w >> 12) & 0xFFFu);
        uint32_t entry = s_lut[s];
        w = ((w ^ (entry & 0xFFFFFFu)) + 0x3579BDu + it) & 0xFFFFFFu;
        acc ^= (entry >> 24) ^ w;
    }
    sink[tid] = acc;
}

// ============================================================================
// K3: GPU SUB-BIT & 1-BIT GOLAY FASTSCAN VS RABITQ-1.0B & FP16-DENSE (D=768)
// ============================================================================

// K3-1: FP16-Dense Baseline (1536 B/vec, 384 half2 SoA words -> 100% coalesced!)
extern "C" __global__ void k3_fp16_dense_scan(
    const uint32_t* __restrict__ db_h2_soa,
    const float* __restrict__ q_768,
    float* __restrict__ out_scores,
    uint32_t N)
{
    __shared__ float sq[768];
    for (uint32_t i = threadIdx.x; i < 768; i += blockDim.x) sq[i] = q_768[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t p = 0; p < 384; ++p) {
            uint32_t raw = db_h2_soa[(size_t)p * N + tid];
            float x0 = f16_to_f32((uint16_t)(raw & 0xFFFFu));
            float x1 = f16_to_f32((uint16_t)(raw >> 16));
            acc = fmaf(x0, sq[2 * p], acc);
            acc = fmaf(x1, sq[2 * p + 1], acc);
        }
        out_scores[tid] = acc;
    }
}

// K3-2: RaBitQ-1.0b Baseline (96 B/vec, 24 uint32 SoA words, 12 KiB float[192][16] shared LUT!)
extern "C" __global__ void k3_rabitq1b_scan(
    const uint32_t* __restrict__ db_u32_soa,
    const float* __restrict__ q_nib_lut, // 192 * 16 floats = 12 KiB
    float* __restrict__ out_scores,
    uint32_t N)
{
    __shared__ float slut[192 * 16];
    for (uint32_t i = threadIdx.x; i < 192 * 16; i += blockDim.x) slut[i] = q_nib_lut[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t w = 0; w < 24; ++w) {
            uint32_t v = db_u32_soa[(size_t)w * N + tid];
            uint32_t b = w * 128u; // 8 nibbles * 16 entries
            acc += slut[b +   0u + ( v        & 0xFu)];
            acc += slut[b +  16u + ((v >>  4) & 0xFu)];
            acc += slut[b +  32u + ((v >>  8) & 0xFu)];
            acc += slut[b +  48u + ((v >> 12) & 0xFu)];
            acc += slut[b +  64u + ((v >> 16) & 0xFu)];
            acc += slut[b +  80u + ((v >> 20) & 0xFu)];
            acc += slut[b +  96u + ((v >> 24) & 0xFu)];
            acc += slut[b + 112u + ((v >> 28) & 0xFu)];
        }
        out_scores[tid] = acc;
    }
}

// K3-3: Golay-[24,8,8] 0.333b (32 B/vec!, 8 uint32 SoA words, DIRECT 16 KiB f16[32][256] block LUT!)
// ZERO runtime bit expansion, ONLY 32 shared-mem lookups per 768D vector!!
extern "C" __global__ void k3_golay_g8_033b_scan(
    const uint32_t* __restrict__ db_u32_soa,
    const uint16_t* __restrict__ q_g8_lut_h16, // 32 * 256 f16 = 16 KiB!
    float* __restrict__ out_scores,
    uint32_t N)
{
    __shared__ uint16_t slut[32 * 256];
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(q_g8_lut_h16);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(slut);
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) dst32[i] = src32[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8; ++w) {
            uint32_t v = db_u32_soa[(size_t)w * N + tid];
            uint32_t b = w * 1024u; // 4 blocks * 256
            acc += f16_to_f32(slut[b +   0u + ( v        & 0xFFu)]);
            acc += f16_to_f32(slut[b + 256u + ((v >>  8) & 0xFFu)]);
            acc += f16_to_f32(slut[b + 512u + ((v >> 16) & 0xFFu)]);
            acc += f16_to_f32(slut[b + 768u + ((v >> 24) & 0xFFu)]);
        }
        out_scores[tid] = acc;
    }
}

// K3-4: Golay-G24 0.500b (48 B/vec, 12 uint32 SoA words = 32 x 12-bit indices, 8 KiB G24 parity + 12 KiB nibble LUT!)
extern "C" __global__ void k3_golay_g24_050b_scan(
    const uint32_t* __restrict__ db_u32_soa, // 12 uint32 per vec: every 3 uint32 = 8 x 12-bit Golay indices!
    const uint16_t* __restrict__ g24_par_4096, // 8 KiB
    const float* __restrict__ q_nib_lut,       // 12 KiB (192 * 16)
    float* __restrict__ out_scores,
    uint32_t N)
{
    __shared__ uint16_t spar[4096];
    __shared__ float slut[192 * 16];
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) spar[i] = g24_par_4096[i];
    for (uint32_t i = threadIdx.x; i < 192 * 16; i += blockDim.x) slut[i] = q_nib_lut[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float acc = 0.0f;
        // 4 groups of 3 uint32 (= 96 bits = 8 x 12-bit Golay blocks = 192D per group!)
        #pragma unroll
        for (uint32_t g = 0; g < 4; ++g) {
            uint32_t w0 = db_u32_soa[(size_t)(3 * g + 0) * N + tid];
            uint32_t w1 = db_u32_soa[(size_t)(3 * g + 1) * N + tid];
            uint32_t w2 = db_u32_soa[(size_t)(3 * g + 2) * N + tid];
            uint32_t ms[8];
            ms[0] =  w0        & 0xFFFu;
            ms[1] = (w0 >> 12) & 0xFFFu;
            ms[2] = ((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0xFFFu;
            ms[3] = (w1 >>  4) & 0xFFFu;
            ms[4] = (w1 >> 16) & 0xFFFu;
            ms[5] = ((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0xFFFu;
            ms[6] = (w2 >>  8) & 0xFFFu;
            ms[7] = (w2 >> 20) & 0xFFFu;
            #pragma unroll
            for (uint32_t k = 0; k < 8; ++k) {
                uint32_t m = ms[k];
                uint32_t p = spar[m];
                uint32_t b = (g * 8u + k) * 96u; // 6 nibbles * 16 entries
                acc += slut[b +  0u + ( m       & 0xFu)];
                acc += slut[b + 16u + ((m >> 4) & 0xFu)];
                acc += slut[b + 32u + ((m >> 8) & 0xFu)];
                acc += slut[b + 48u + ( p       & 0xFu)];
                acc += slut[b + 64u + ((p >> 4) & 0xFu)];
                acc += slut[b + 80u + ((p >> 8) & 0xFu)];
            }
        }
        out_scores[tid] = acc;
    }
}

// K3-5: 2xGolay 1.000b (96 B/vec = 2 x 48B G24 sharing the EXACT SAME 20 KiB shared mem!)
extern "C" __global__ void k3_golay_2xgolay_100b_scan(
    const uint32_t* __restrict__ db_m1_soa,
    const uint32_t* __restrict__ db_m2_soa,
    const uint16_t* __restrict__ g24_par_4096,
    const float* __restrict__ q_nib_lut,
    float* __restrict__ out_scores,
    uint32_t N)
{
    __shared__ uint16_t spar[4096];
    __shared__ float slut[192 * 16];
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) spar[i] = g24_par_4096[i];
    for (uint32_t i = threadIdx.x; i < 192 * 16; i += blockDim.x) slut[i] = q_nib_lut[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {
        float a1 = 0.0f, a2 = 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 4; ++g) {
            uint32_t u0 = db_m1_soa[(size_t)(3 * g + 0) * N + tid];
            uint32_t u1 = db_m1_soa[(size_t)(3 * g + 1) * N + tid];
            uint32_t u2 = db_m1_soa[(size_t)(3 * g + 2) * N + tid];
            uint32_t v0 = db_m2_soa[(size_t)(3 * g + 0) * N + tid];
            uint32_t v1 = db_m2_soa[(size_t)(3 * g + 1) * N + tid];
            uint32_t v2 = db_m2_soa[(size_t)(3 * g + 2) * N + tid];
            uint32_t m1s[8] = {
                u0 & 0xFFFu, (u0 >> 12) & 0xFFFu, ((u0 >> 24) | ((u1 & 0xFu) << 8)) & 0xFFFu,
                (u1 >> 4) & 0xFFFu, (u1 >> 16) & 0xFFFu, ((u1 >> 28) | ((u2 & 0xFFu) << 4)) & 0xFFFu,
                (u2 >> 8) & 0xFFFu, (u2 >> 20) & 0xFFFu
            };
            uint32_t m2s[8] = {
                v0 & 0xFFFu, (v0 >> 12) & 0xFFFu, ((v0 >> 24) | ((v1 & 0xFu) << 8)) & 0xFFFu,
                (v1 >> 4) & 0xFFFu, (v1 >> 16) & 0xFFFu, ((v1 >> 28) | ((v2 & 0xFFu) << 4)) & 0xFFFu,
                (v2 >> 8) & 0xFFFu, (v2 >> 20) & 0xFFFu
            };
            #pragma unroll
            for (uint32_t k = 0; k < 8; ++k) {
                uint32_t m1 = m1s[k], p1 = spar[m1];
                uint32_t m2 = m2s[k], p2 = spar[m2];
                uint32_t b = (g * 8u + k) * 96u;
                a1 += slut[b +  0u + ( m1       & 0xFu)] + slut[b + 16u + ((m1 >> 4) & 0xFu)]
                    + slut[b + 32u + ((m1 >> 8) & 0xFu)] + slut[b + 48u + ( p1       & 0xFu)]
                    + slut[b + 64u + ((p1 >> 4) & 0xFu)] + slut[b + 80u + ((p1 >> 8) & 0xFu)];
                a2 += slut[b +  0u + ( m2       & 0xFu)] + slut[b + 16u + ((m2 >> 4) & 0xFu)]
                    + slut[b + 32u + ((m2 >> 8) & 0xFu)] + slut[b + 48u + ( p2       & 0xFu)]
                    + slut[b + 64u + ((p2 >> 4) & 0xFu)] + slut[b + 80u + ((p2 >> 8) & 0xFu)];
            }
        }
        out_scores[tid] = 1.5f * a1 + a2;
    }
}
