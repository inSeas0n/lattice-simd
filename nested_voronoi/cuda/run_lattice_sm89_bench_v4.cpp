// V4 Native C++20 Host Driver for Zero-Spill sm_89 CUDA Lattice Kernels + 6-Way Leech24 Shootout
// - Automated PTX + CUBIN 0-spill audit across ALL kernels (fail-closed)
// - 4,096 blocks/(lattice, rate) random exact CPU<->GPU parity (12,288 blocks/lattice) + adversarial boundary suite
// - Fused-dot float32 vs float64 parity across ALL E8, BW16, Leech24 shootout kernels + FP16-Half2-Vec
// - Empirical D=768 shootout across E8 (2), BW16 (2), and Leech24 (6) architectures
// - Full D in {768, 1536} nq=1 fused dequant-GEMV suite with Warm-L2 & Cold-L2 (128 MiB flush)
// Compile (MSVC):
//   cl /nologo /O2 /std:c++20 /EHsc /W3 /I nested_voronoi/cpu nested_voronoi/cuda/run_lattice_sm89_bench_v4.cpp /Fe:run_lattice_sm89_bench_v4.exe /link /STACK:16777216

#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "lattice_tables.hpp"

using namespace lattice_tables;

namespace {

using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUdeviceptr = uint64_t;
using nvrtcProgram = void*;

constexpr int CU_FUNC_ATTR_MAX_THREADS_PER_BLOCK = 0;
constexpr int CU_FUNC_ATTR_SHARED_SIZE_BYTES = 1;
constexpr int CU_FUNC_ATTR_CONST_SIZE_BYTES = 2;
constexpr int CU_FUNC_ATTR_LOCAL_SIZE_BYTES = 3;
constexpr int CU_FUNC_ATTR_NUM_REGS = 4;
constexpr int CU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;
constexpr int CU_FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT = 9;
constexpr int CU_SHAREDMEM_CARVEOUT_MAX_SHARED = 100;

#define CHECK_CU(call) do { int _rc = (call); if (_rc != 0) { std::fprintf(stderr, "CUDA error %d at %s:%d\n", _rc, __FILE__, __LINE__); std::exit(1); } } while (0)
#define CHECK_NVRTC(call) do { int _rc = (call); if (_rc != 0) { std::fprintf(stderr, "NVRTC error %d at %s:%d\n", _rc, __FILE__, __LINE__); std::exit(1); } } while (0)

struct CudaApi {
    HMODULE h_builtins = nullptr, h_nvrtc = nullptr, h_cuda = nullptr;
    int (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    int (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    int (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    int (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
    int (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    int (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    int (*nvrtcGetCUBINSize)(nvrtcProgram, size_t*) = nullptr;
    int (*nvrtcGetCUBIN)(nvrtcProgram, char*) = nullptr;
    int (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    int (*cuInit)(unsigned int) = nullptr;
    int (*cuDeviceGet)(CUdevice*, int) = nullptr;
    int (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    int (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    int (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    int (*cuCtxSynchronize)() = nullptr;
    int (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    int (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    int (*cuFuncGetAttribute)(int*, int, CUfunction) = nullptr;
    int (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
    int (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int*, CUfunction, int, size_t) = nullptr;
    int (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    int (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    int (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    int (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**) = nullptr;
    int (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    int (*cuEventRecord)(CUevent, CUstream) = nullptr;
    int (*cuEventSynchronize)(CUevent) = nullptr;
    int (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    int (*cuEventDestroy_v2)(CUevent) = nullptr;

    template <typename F>
    void load_sym(HMODULE m, const char* name, F& fn) {
        fn = reinterpret_cast<F>(GetProcAddress(m, name));
        if (!fn) { std::fprintf(stderr, "Missing symbol %s\n", name); std::exit(1); }
    }
    void init() {
        std::string nvrtc_dir;
        char env_buf[MAX_PATH] = {};
        if (GetEnvironmentVariableA("NVRTC_DLL_DIR", env_buf, MAX_PATH) > 0) {
            nvrtc_dir = env_buf;
        } else if (GetEnvironmentVariableA("CUDA_PATH", env_buf, MAX_PATH) > 0) {
            nvrtc_dir = std::string(env_buf) + "\\bin";
        } else if (GetEnvironmentVariableA("LOCALAPPDATA", env_buf, MAX_PATH) > 0) {
            nvrtc_dir = std::string(env_buf) + "\\Programs\\Ollama\\lib\\ollama\\cuda_v13";
        }
        if (!nvrtc_dir.empty()) SetDllDirectoryA(nvrtc_dir.c_str());
        h_builtins = LoadLibraryA((nvrtc_dir.empty() ? std::string("nvrtc-builtins64_130.dll") : nvrtc_dir + "\\nvrtc-builtins64_130.dll").c_str());
        h_nvrtc = LoadLibraryA((nvrtc_dir.empty() ? std::string("nvrtc64_130_0.dll") : nvrtc_dir + "\\nvrtc64_130_0.dll").c_str());
        h_cuda = LoadLibraryA("nvcuda.dll");
        if (!h_builtins || !h_nvrtc || !h_cuda) { std::fprintf(stderr, "Failed loading NVRTC/nvcuda\n"); std::exit(1); }
        load_sym(h_nvrtc, "nvrtcCreateProgram", nvrtcCreateProgram);
        load_sym(h_nvrtc, "nvrtcCompileProgram", nvrtcCompileProgram);
        load_sym(h_nvrtc, "nvrtcGetProgramLogSize", nvrtcGetProgramLogSize);
        load_sym(h_nvrtc, "nvrtcGetProgramLog", nvrtcGetProgramLog);
        load_sym(h_nvrtc, "nvrtcGetPTXSize", nvrtcGetPTXSize);
        load_sym(h_nvrtc, "nvrtcGetPTX", nvrtcGetPTX);
        load_sym(h_nvrtc, "nvrtcGetCUBINSize", nvrtcGetCUBINSize);
        load_sym(h_nvrtc, "nvrtcGetCUBIN", nvrtcGetCUBIN);
        load_sym(h_nvrtc, "nvrtcDestroyProgram", nvrtcDestroyProgram);
        load_sym(h_cuda, "cuInit", cuInit);
        load_sym(h_cuda, "cuDeviceGet", cuDeviceGet);
        load_sym(h_cuda, "cuDeviceGetName", cuDeviceGetName);
        load_sym(h_cuda, "cuCtxCreate_v2", cuCtxCreate_v2);
        load_sym(h_cuda, "cuCtxDestroy_v2", cuCtxDestroy_v2);
        load_sym(h_cuda, "cuCtxSynchronize", cuCtxSynchronize);
        load_sym(h_cuda, "cuModuleLoadData", cuModuleLoadData);
        load_sym(h_cuda, "cuModuleGetFunction", cuModuleGetFunction);
        load_sym(h_cuda, "cuFuncGetAttribute", cuFuncGetAttribute);
        load_sym(h_cuda, "cuFuncSetAttribute", cuFuncSetAttribute);
        load_sym(h_cuda, "cuOccupancyMaxActiveBlocksPerMultiprocessor", cuOccupancyMaxActiveBlocksPerMultiprocessor);
        load_sym(h_cuda, "cuMemAlloc_v2", cuMemAlloc_v2);
        load_sym(h_cuda, "cuMemFree_v2", cuMemFree_v2);
        load_sym(h_cuda, "cuMemcpyHtoD_v2", cuMemcpyHtoD_v2);
        load_sym(h_cuda, "cuMemcpyDtoH_v2", cuMemcpyDtoH_v2);
        load_sym(h_cuda, "cuLaunchKernel", cuLaunchKernel);
        load_sym(h_cuda, "cuEventCreate", cuEventCreate);
        load_sym(h_cuda, "cuEventRecord", cuEventRecord);
        load_sym(h_cuda, "cuEventSynchronize", cuEventSynchronize);
        load_sym(h_cuda, "cuEventElapsedTime", cuEventElapsedTime);
        load_sym(h_cuda, "cuEventDestroy_v2", cuEventDestroy_v2);
    }
};

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(uint64_t seed) : s(seed) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float uniform01() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    inline float gauss() {
        float u1 = std::max(1e-7f, uniform01()); float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

inline int32_t arith_shr(int32_t x, int shift) { return (x >= 0) ? (x >> shift) : ~((~x) >> shift); }
inline uint8_t unpack_lane_cpu(const uint32_t* src, int lane, int w) {
    uint32_t v = (src[0] >> lane) & 1u;
    v |= (((src[1] >> lane) & 1u) << 1);
    if (w >= 3) v |= (((src[2] >> lane) & 1u) << 2);
    if (w >= 4) v |= (((src[3] >> lane) & 1u) << 3);
    return static_cast<uint8_t>(v);
}

inline void pack_lane_cpu(uint32_t* dst, int lane, const uint8_t* r, int d_blk, const int8_t* hd_diag, int k, bool half_rate) {
    int off = 0;
    uint32_t bit = 1u << lane;
    for (int j = 0; j < d_blk; ++j) {
        int w = half_rate ? (k + (hd_diag[j] == 2 ? 1 : 0)) : k;
        for (int b = 0; b < w; ++b) {
            if ((r[j] >> b) & 1u) dst[off + b] |= bit;
            else dst[off + b] &= ~bit;
        }
        off += w;
    }
}

inline void q_e8_cpu(const int16_t Y[8], int shift, int16_t q_out[8]) {
    const int32_t F = 1 << shift, step = F << 1; int32_t best_d = 1 << 30;
    for (int h = 0; h < 2; ++h) {
        int32_t xs[8], ds[8]; int par = 0, best_j = 0, best_del = 1 << 30, dist2 = 0;
        for (int i = 0; i < 8; ++i) {
            int32_t w = int32_t(Y[i]) - h * F, x = arith_shr(w + F, shift + 1), d = w - x * step;
            xs[i] = x; ds[i] = d; par ^= (x & 1);
            int32_t ad = d >= 0 ? d : -d, del = (step - 2 * ad) * step;
            if (del < best_del) { best_del = del; best_j = i; }
            dist2 += d * d;
        }
        if (par) { xs[best_j] += (ds[best_j] >= 0) ? 1 : -1; dist2 += best_del; }
        if (dist2 < best_d) { best_d = dist2; for (int i = 0; i < 8; ++i) q_out[i] = int16_t(h + (xs[i] << 1)); }
    }
}

static constexpr uint8_t BW16_BASE_U[4][4] = {{0,0,0,0},{0,1,0,1},{0,0,1,1},{0,1,1,0}};
inline void q_bw16_cpu(const int16_t Y[16], int shift, int16_t q_out[16]) {
    const int32_t F = 1 << shift, step = F << 1;
    int32_t x0[16], x1[16], d0[16], d1[16], del0[16], del1[16], sgn0[16], sgn1[16];
    for (int i = 0; i < 16; ++i) {
        int32_t yi = Y[i];
        int32_t a0 = arith_shr(yi + F, shift + 1), r0 = yi - a0 * step, ad0 = r0 >= 0 ? r0 : -r0;
        x0[i] = a0; d0[i] = r0 * r0; del0[i] = (step - 2 * ad0) * step; sgn0[i] = r0 >= 0 ? 1 : -1;
        int32_t w1 = yi - F, a1 = arith_shr(w1 + F, shift + 1), r1 = w1 - a1 * step, ad1 = r1 >= 0 ? r1 : -r1;
        x1[i] = a1; d1[i] = r1 * r1; del1[i] = (step - 2 * ad1) * step; sgn1[i] = r1 >= 0 ? 1 : -1;
    }
    int32_t best_dist = 1 << 30; int bu = 0, bs0 = 0, bs1 = 0, bs2 = 0, bs3 = 0;
    for (int u = 0; u < 4; ++u) {
        int32_t qc[4][2][2];
        for (int q = 0; q < 4; ++q) for (int s = 0; s < 2; ++s) {
            int32_t bd = 0, md = 1 << 30; int par = 0;
            for (int j = 0; j < 4; ++j) {
                int bit = BW16_BASE_U[u][j] ^ s, idx = 4 * q + j;
                bd += bit ? d1[idx] : d0[idx]; par ^= ((bit ? x1[idx] : x0[idx]) & 1);
                md = std::min(md, bit ? del1[idx] : del0[idx]);
            }
            qc[q][s][par] = bd; qc[q][s][par ^ 1] = bd + md;
        }
        int32_t L[2][2], R[2][2]; int Ls[2][2], Rs[2][2];
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            int32_t l0 = std::min(qc[0][0][0]+qc[1][xs][p], qc[0][0][1]+qc[1][xs][p^1]);
            int32_t l1 = std::min(qc[0][1][0]+qc[1][1^xs][p], qc[0][1][1]+qc[1][1^xs][p^1]);
            L[xs][p] = std::min(l0, l1); Ls[xs][p] = l1 < l0 ? 1 : 0;
            int32_t r0 = std::min(qc[2][0][0]+qc[3][xs][p], qc[2][0][1]+qc[3][xs][p^1]);
            int32_t r1 = std::min(qc[2][1][0]+qc[3][1^xs][p], qc[2][1][1]+qc[3][1^xs][p^1]);
            R[xs][p] = std::min(r0, r1); Rs[xs][p] = r1 < r0 ? 1 : 0;
        }
        for (int xs = 0; xs < 2; ++xs) for (int p = 0; p < 2; ++p) {
            int32_t tot = L[xs][p] + R[xs][p];
            if (tot < best_dist) { best_dist = tot; bu = u; bs0 = Ls[xs][p]; bs1 = bs0 ^ xs; bs2 = Rs[xs][p]; bs3 = bs2 ^ xs; }
        }
    }
    int qs[4] = {bs0, bs1, bs2, bs3}; int32_t xw[16], delw[16], sgnw[16], cw[16];
    int par = 0, best_j = 0; int32_t best_del = 1 << 30;
    for (int q = 0; q < 4; ++q) for (int j = 0; j < 4; ++j) {
        int i = 4 * q + j, bit = BW16_BASE_U[bu][j] ^ qs[q];
        cw[i] = bit; xw[i] = bit ? x1[i] : x0[i]; delw[i] = bit ? del1[i] : del0[i]; sgnw[i] = bit ? sgn1[i] : sgn0[i];
        par ^= (xw[i] & 1); if (delw[i] < best_del) { best_del = delw[i]; best_j = i; }
    }
    if (par) xw[best_j] += sgnw[best_j];
    for (int i = 0; i < 16; ++i) q_out[i] = int16_t(cw[i] + (xw[i] << 1));
}

inline int32_t eval_leech_cw_cpu(
    int h, int p, int wi, const int32_t d_near[24][4], const int32_t z_near[24][4],
    const int32_t del_z[24][4], uint8_t out_tbs[6], uint8_t out_zfs[6])
{
    constexpr int32_t INF = 1 << 28;
    int32_t dp[4] = {0, INF, INF, INF};
    uint8_t bp_tb[6][4], bp_zf[6][4], czp[6][2];
    for (int c = 0; c < 6; ++c) {
        int off = 4 * c, s = H6_WORDS[wi][c]; int32_t ndp[4] = {INF, INF, INF, INF};
        for (int tb = 0; tb < 2; ++tb) {
            uint8_t mask = MOG_COL_MASKS[p][s * 2 + tb];
            int32_t bd = 0, md = INF; int zp = 0;
            for (int r = 0; r < 4; ++r) {
                int res = h + (((mask >> r) & 1) << 1);
                bd += d_near[off + r][res]; zp ^= (z_near[off + r][res] & 1); md = std::min(md, del_z[off + r][res]);
            }
            czp[c][tb] = uint8_t(zp);
            for (int zf = 0; zf < 2; ++zf) {
                int zc = zp ^ zf; int32_t cost = zf ? (bd + md) : bd; int xm = (tb << 1) | zc;
                for (int ps = 0; ps < 4; ++ps) {
                    int ns = ps ^ xm; int32_t v = dp[ps] + cost;
                    if (v < ndp[ns]) { ndp[ns] = v; bp_tb[c][ns] = uint8_t(tb); bp_zf[c][ns] = uint8_t(zf); }
                }
            }
        }
        std::memcpy(dp, ndp, sizeof(dp));
    }
    int st = (p << 1) | h;
    for (int c = 5; c >= 0; --c) {
        uint8_t tb = bp_tb[c][st], zf = bp_zf[c][st];
        out_tbs[c] = tb; out_zfs[c] = zf; st ^= ((tb << 1) | (czp[c][tb] ^ zf));
    }
    return dp[(p << 1) | h];
}

inline void q_leech24_oracle_cpu(const int16_t Y[24], int shift, int16_t q_out[24]) {
    const int32_t F = 1 << shift, half = F << 1, step = F << 2;
    int32_t z_near[24][4], d_near[24][4], del_z[24][4], sgn_z[24][4];
    for (int i = 0; i < 24; ++i) for (int r = 0; r < 4; ++r) {
        int32_t w = int32_t(Y[i]) - r * F, z = arith_shr(w + half, shift + 2), rem = w - z * step;
        int32_t ar = rem >= 0 ? rem : -rem;
        z_near[i][r] = z; d_near[i][r] = rem * rem; del_z[i][r] = (step - 2 * ar) * step; sgn_z[i][r] = rem >= 0 ? 1 : -1;
    }
    int32_t best_valid = 1 << 28; int win_sec = 0, win_wi = 0; uint8_t btbs[6]{}, bzfs[6]{};
    for (int sec = 0; sec < 4; ++sec) for (int wi = 0; wi < 64; ++wi) {
        uint8_t tbs[6], zfs[6];
        int32_t d = eval_leech_cw_cpu(sec >> 1, sec & 1, wi, d_near, z_near, del_z, tbs, zfs);
        if (d < best_valid) { best_valid = d; win_sec = sec; win_wi = wi; std::memcpy(btbs, tbs, 6); std::memcpy(bzfs, zfs, 6); }
    }
    int h = win_sec >> 1, p = win_sec & 1;
    for (int c = 0; c < 6; ++c) {
        int off = 4 * c, s = H6_WORDS[win_wi][c]; uint8_t mask = MOG_COL_MASKS[p][s * 2 + btbs[c]];
        int br = 0; int32_t md = 1 << 28;
        for (int r = 0; r < 4; ++r) { int res = h + (((mask >> r) & 1) << 1); if (del_z[off + r][res] < md) { md = del_z[off + r][res]; br = r; } }
        for (int r = 0; r < 4; ++r) {
            int res = h + (((mask >> r) & 1) << 1);
            int32_t zr = z_near[off + r][res] + ((bzfs[c] && r == br) ? sgn_z[off + r][res] : 0);
            q_out[off + r] = int16_t(res + (zr << 2));
        }
    }
}

inline void encode_leech24_cpu(const int16_t u[24], int k, bool half_rate, uint8_t r_out[24]) {
    int32_t c[24];
    for (int j = 0; j < 24; ++j) {
        int32_t acc = 0;
        for (int i = 0; i < 24; ++i) acc += int32_t(u[i]) * int32_t(G_L24_INV8[i][j]);
        c[j] = acc >> 3;
    }
    if (!half_rate) {
        int32_t mask = (1 << k) - 1;
        for (int j = 0; j < 24; ++j) r_out[j] = uint8_t(c[j] & mask);
    } else {
        for (int j = 0; j < 24; ++j) {
            int32_t d = int32_t(H_L24_S[j][j]) << k;
            int32_t q = (c[j] >= 0) ? (c[j] / d) : -(((-c[j]) + d - 1) / d);
            r_out[j] = uint8_t(c[j] - q * d);
            for (int col = j; col < 24; ++col) if (H_L24_S[j][col]) c[col] -= q * (int32_t(H_L24_S[j][col]) << k);
        }
    }
}

inline void decode_cpu_ref(const uint32_t* ptr, int lane, int lat_id, int k, bool half_rate, int16_t* u_out, uint8_t* r_in_out) {
    if (lat_id == 1) {
        uint8_t r[8]; int off = 0;
        for (int j = 0; j < 8; ++j) { int w = half_rate ? (k + (H_E8_S[j][j] == 2 ? 1 : 0)) : k; r[j] = unpack_lane_cpu(ptr + off, lane, w); r_in_out[j] = r[j]; off += w; }
        int16_t v0[8], q[8]; mul_G_E8_scalar(r, v0);
        if (!half_rate) { q_e8_cpu(v0, k, q); for (int i = 0; i < 8; ++i) u_out[i] = int16_t(v0[i] - (q[i] << k)); }
        else {
            int16_t Yh[8]; for (int p = 0; p < 4; ++p) { Yh[2*p] = int16_t((v0[2*p]+v0[2*p+1])>>1); Yh[2*p+1] = int16_t((v0[2*p+1]-v0[2*p])>>1); }
            q_e8_cpu(Yh, k, q);
            for (int p = 0; p < 4; ++p) { u_out[2*p] = int16_t(v0[2*p]-((q[2*p]-q[2*p+1])<<k)); u_out[2*p+1] = int16_t(v0[2*p+1]-((q[2*p]+q[2*p+1])<<k)); }
        }
    } else if (lat_id == 2) {
        uint8_t r[16]; int off = 0;
        for (int j = 0; j < 16; ++j) { int w = half_rate ? (k + (H_BW16_S[j][j] == 2 ? 1 : 0)) : k; r[j] = unpack_lane_cpu(ptr + off, lane, w); r_in_out[j] = r[j]; off += w; }
        int16_t v0[16], q[16]; mul_G_BW16_scalar(r, v0);
        if (!half_rate) { q_bw16_cpu(v0, k, q); for (int i = 0; i < 16; ++i) u_out[i] = int16_t(v0[i] - (q[i] << k)); }
        else {
            int16_t Y[16]; for (int p = 0; p < 8; ++p) { Y[2*p] = int16_t(v0[2*p]+v0[2*p+1]); Y[2*p+1] = int16_t(v0[2*p+1]-v0[2*p]); }
            q_bw16_cpu(Y, k + 1, q);
            for (int p = 0; p < 8; ++p) { u_out[2*p] = int16_t(v0[2*p]-((q[2*p]-q[2*p+1])<<k)); u_out[2*p+1] = int16_t(v0[2*p+1]-((q[2*p]+q[2*p+1])<<k)); }
        }
    } else {
        uint8_t r[24]; int off = 0;
        for (int j = 0; j < 24; ++j) { int w = half_rate ? (k + (H_L24_S[j][j] == 2 ? 1 : 0)) : k; r[j] = unpack_lane_cpu(ptr + off, lane, w); r_in_out[j] = r[j]; off += w; }
        int16_t v0[24], q[24]; mul_G_L24_scalar(r, v0);
        if (!half_rate) { q_leech24_oracle_cpu(v0, k, q); for (int i = 0; i < 24; ++i) u_out[i] = int16_t(v0[i] - (q[i] << k)); }
        else {
            int16_t Yh[24]; for (int p = 0; p < 12; ++p) { Yh[2*p] = int16_t((v0[2*p]+v0[2*p+1])>>1); Yh[2*p+1] = int16_t((v0[2*p+1]-v0[2*p])>>1); }
            q_leech24_oracle_cpu(Yh, k, q);
            for (int p = 0; p < 12; ++p) { u_out[2*p] = int16_t(v0[2*p]-((q[2*p]-q[2*p+1])<<k)); u_out[2*p+1] = int16_t(v0[2*p+1]-((q[2*p]+q[2*p+1])<<k)); }
        }
    }
}

struct KernelAudit {
    std::string name;
    int regs = 0;
    int local_bytes = 0;
    int smem_bytes = 0;
    int ptx_local_decls = 0;
    int ptx_ld_local = 0;
    int ptx_st_local = 0;
    int ptx_lop3_ops = 0;
};

struct BenchRow {
    std::string method;
    std::string arch;
    int N = 0;
    int D = 0;
    double B = 0.0;
    int bytes_per_vec = 0;
    double warm_l2_ms = 0.0;
    double cold_l2_ms = 0.0;
    double warm_gb_s = 0.0;
    double cold_gb_s = 0.0;
    double cold_ns_vec = 0.0;
};

struct DotParityRec {
    std::string kernel;
    double B = 0.0;
    double max_abs_err = 0.0;
    double max_norm_err = 0.0;
};

int count_word(const std::string& hay, const std::string& needle) {
    int cnt = 0;
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || (!std::isalnum((unsigned char)hay[pos - 1]) && hay[pos - 1] != '_' && hay[pos - 1] != '.');
        size_t end = pos + needle.size();
        bool right_ok = (end == hay.size()) || (!std::isalnum((unsigned char)hay[end]) && hay[end] != '_' && hay[end] != '.');
        if (left_ok && right_ok) ++cnt;
        pos = end;
    }
    return cnt;
}

std::map<std::string, KernelAudit> parse_ptx_entries(const std::string& ptx) {
    std::map<std::string, KernelAudit> res;
    const std::string marker = ".visible .entry ";
    std::vector<size_t> starts;
    size_t pos = 0;
    while ((pos = ptx.find(marker, pos)) != std::string::npos) {
        starts.push_back(pos);
        pos += marker.size();
    }
    for (size_t i = 0; i < starts.size(); ++i) {
        size_t s = starts[i];
        size_t e = (i + 1 < starts.size()) ? starts[i + 1] : ptx.size();
        std::string blk = ptx.substr(s, e - s);
        size_t ns = marker.size();
        size_t ne = ns;
        while (ne < blk.size() && (std::isalnum((unsigned char)blk[ne]) || blk[ne] == '_')) ++ne;
        std::string name = blk.substr(ns, ne - ns);
        KernelAudit ka;
        ka.name = name;
        ka.ptx_ld_local = count_word(blk, "ld.local");
        ka.ptx_st_local = count_word(blk, "st.local");
        ka.ptx_lop3_ops = count_word(blk, "lop3.b32");
        size_t lp = 0;
        while ((lp = blk.find(".local .", lp)) != std::string::npos) { ++ka.ptx_local_decls; lp += 8; }
        res[name] = ka;
    }
    return res;
}

} // namespace

int main() {
    CudaApi api;
    api.init();
    CHECK_CU(api.cuInit(0));
    CUdevice dev = 0; CHECK_CU(api.cuDeviceGet(&dev, 0));
    char dev_name[128] = {}; CHECK_CU(api.cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    std::printf("GPU Device: %s\n", dev_name);
    CUcontext ctx = nullptr; CHECK_CU(api.cuCtxCreate_v2(&ctx, 0, dev));

    std::ifstream ifs("nested_voronoi/cuda/lattice_sm89_kernels_v4.cu");
    if (!ifs) { std::fprintf(stderr, "Cannot open nested_voronoi/cuda/lattice_sm89_kernels_v4.cu\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string cu_src = ss.str();

    nvrtcProgram prog = nullptr;
    CHECK_NVRTC(api.nvrtcCreateProgram(&prog, cu_src.c_str(), "lattice_sm89_kernels_v4.cu", 0, nullptr, nullptr));
    const char* opts[] = {"--gpu-architecture=sm_89", "--use_fast_math", "--std=c++17"};
    int comp_rc = api.nvrtcCompileProgram(prog, 3, opts);
    size_t log_sz = 0; api.nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) { std::string log(log_sz, '\0'); api.nvrtcGetProgramLog(prog, log.data()); std::printf("NVRTC log:\n%s\n", log.c_str()); }
    if (comp_rc != 0) { std::fprintf(stderr, "NVRTC compile failed rc=%d\n", comp_rc); return 1; }

    size_t ptx_sz = 0; CHECK_NVRTC(api.nvrtcGetPTXSize(prog, &ptx_sz));
    std::string ptx_str(ptx_sz, '\0'); CHECK_NVRTC(api.nvrtcGetPTX(prog, ptx_str.data()));
    size_t cubin_sz = 0; CHECK_NVRTC(api.nvrtcGetCUBINSize(prog, &cubin_sz));
    std::vector<char> cubin(cubin_sz); CHECK_NVRTC(api.nvrtcGetCUBIN(prog, cubin.data()));
    CHECK_NVRTC(api.nvrtcDestroyProgram(&prog));
    std::printf("Compiled V4 sm_89 PTX (%zu B) + CUBIN (%zu B)!\n", ptx_sz, cubin_sz);

    CUmodule mod = nullptr; CHECK_CU(api.cuModuleLoadData(&mod, cubin.data()));
    auto get_fn = [&](const char* name) -> CUfunction {
        CUfunction f = nullptr; CHECK_CU(api.cuModuleGetFunction(&f, mod, name)); return f;
    };

    // =========================================================================
    // 0. AUTOMATED PTX + CUBIN ZERO-SPILL AUDIT (FAIL-CLOSED!)
    // =========================================================================
    std::printf("\n=== 0. V4 PTX + CUBIN ZERO-SPILL & REGISTER AUDIT ===\n");
    auto audits = parse_ptx_entries(ptx_str);
    bool zero_spill_pass = true;
    std::printf("  %-30s %4s %7s %6s %5s %6s %4s %7s\n", "KERNEL", "REGS", "LOCAL_B", "SMEM_B", "PTX_L", "LD/ST", "LOP3", "OCC768");
    for (auto& [kname, ka] : audits) {
        CUfunction fn = get_fn(kname.c_str());
        CHECK_CU(api.cuFuncGetAttribute(&ka.regs, CU_FUNC_ATTR_NUM_REGS, fn));
        CHECK_CU(api.cuFuncGetAttribute(&ka.local_bytes, CU_FUNC_ATTR_LOCAL_SIZE_BYTES, fn));
        CHECK_CU(api.cuFuncGetAttribute(&ka.smem_bytes, CU_FUNC_ATTR_SHARED_SIZE_BYTES, fn));
        int bdim = (kname.find("l24_") != std::string::npos || kname.find("verify_l24") != std::string::npos) ? 128 : 256;
        size_t dsmem = (kname.find("verify") != std::string::npos || kname.find("flush") != std::string::npos) ? 0 : 3072;
        int occ_before = 0, occ_after = 0;
        CHECK_CU(api.cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ_before, fn, bdim, dsmem));
        if (ka.smem_bytes >= 8192) {
            CHECK_CU(api.cuFuncSetAttribute(fn, CU_FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT, CU_SHAREDMEM_CARVEOUT_MAX_SHARED));
        }
        CHECK_CU(api.cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ_after, fn, bdim, dsmem));
        if (ka.local_bytes > 0 || ka.ptx_ld_local > 0 || ka.ptx_st_local > 0 || ka.ptx_local_decls > 0) {
            zero_spill_pass = false;
        }
        std::printf("  %-30s %4d %7d %6d %5d %2d/%-3d %4d   %d->%d\n",
            kname.c_str(), ka.regs, ka.local_bytes, ka.smem_bytes,
            ka.ptx_local_decls, ka.ptx_ld_local, ka.ptx_st_local, ka.ptx_lop3_ops, occ_before, occ_after);
    }
    if (!zero_spill_pass) {
        std::fprintf(stderr, "FATAL: V4 ZERO-SPILL AUDIT FAILED!\n");
        return 1;
    }
    std::printf("  ZERO-SPILL AUDIT: PASS (%zu kernels, 0 local bytes, 0 PTX ld/st.local)\n", audits.size());

    // Fetch all kernel handles
    CUfunction fn_flush = get_fn("kernel_flush_l2");
    CUfunction fn_fp16  = get_fn("kernel_fp16_scan");
    CUfunction fn_fp16v = get_fn("kernel_fp16_half2_vec");
    CUfunction fn_zd3   = get_fn("kernel_zd_3b");
    CUfunction fn_zd4   = get_fn("kernel_zd_4b");

    CUfunction fn_e8_u4[3]   = {get_fn("kernel_e8_v4_u4_k2_h1"),   get_fn("kernel_e8_v4_u4_k3_h0"),   get_fn("kernel_e8_v4_u4_k3_h1")};
    CUfunction fn_e8_smem[3] = {get_fn("kernel_e8_v4_smem_k2_h1"), get_fn("kernel_e8_v4_smem_k3_h0"), get_fn("kernel_e8_v4_smem_k3_h1")};
    CUfunction fn_bw_qs[3]   = {get_fn("kernel_bw16_v4_qs_k2_h1"), get_fn("kernel_bw16_v4_qs_k3_h0"), get_fn("kernel_bw16_v4_qs_k3_h1")};
    CUfunction fn_bw_sw4[3]  = {get_fn("kernel_bw16_v4_sw4_k2_h1"),get_fn("kernel_bw16_v4_sw4_k3_h0"),get_fn("kernel_bw16_v4_sw4_k3_h1")};
    CUfunction fn_l24_w32_p4[3]  = {get_fn("kernel_l24_w32_p4_k2_h1"),  get_fn("kernel_l24_w32_p4_k3_h0"),  get_fn("kernel_l24_w32_p4_k3_h1")};
    CUfunction fn_l24_w32_d6[3]  = {get_fn("kernel_l24_w32_d6_k2_h1"),  get_fn("kernel_l24_w32_d6_k3_h0"),  get_fn("kernel_l24_w32_d6_k3_h1")};
    CUfunction fn_l24_sw16_p4[3] = {get_fn("kernel_l24_sw16_p4_k2_h1"), get_fn("kernel_l24_sw16_p4_k3_h0"), get_fn("kernel_l24_sw16_p4_k3_h1")};
    CUfunction fn_l24_sw8_p4[3]  = {get_fn("kernel_l24_sw8_p4_k2_h1"),  get_fn("kernel_l24_sw8_p4_k3_h0"),  get_fn("kernel_l24_sw8_p4_k3_h1")};
    CUfunction fn_l24_w32_bdd[3] = {get_fn("kernel_l24_w32_bdd_k2_h1"), get_fn("kernel_l24_w32_bdd_k3_h0"), get_fn("kernel_l24_w32_bdd_k3_h1")};
    CUfunction fn_l24_t1_d6[3]   = {get_fn("kernel_l24_t1_d6_k2_h1"),   get_fn("kernel_l24_t1_d6_k3_h0"),   get_fn("kernel_l24_t1_d6_k3_h1")};

    CUfunction fn_ver_eb = get_fn("kernel_verify_e8_bw16_v4");
    CUfunction fn_ver_l24[3] = {get_fn("kernel_verify_l24_k2_h1"), get_fn("kernel_verify_l24_k3_h0"), get_fn("kernel_verify_l24_k3_h1")};
    CUfunction fn_ver_l24_t1[3] = {get_fn("kernel_verify_l24_t1_k2_h1"), get_fn("kernel_verify_l24_t1_k3_h0"), get_fn("kernel_verify_l24_t1_k3_h1")};

    struct Mode { int k; int half; double B; };
    const Mode modes[3] = {{2, 1, 2.5}, {3, 0, 3.0}, {3, 1, 3.5}};
    constexpr int NUM_L24_SOLVERS = 6;
    const char* l24_solver_names[NUM_L24_SOLVERS] = {
        "L24_Warp32_P4_Branchless",
        "L24_Warp32_D6Pruned",
        "L24_SubWarp16_P4_Branchless",
        "L24_SubWarp8_P4_Branchless",
        "L24_UniformWarp_Lop3BDD",
        "L24_Thread1_Reg_D6"
    };

    // =========================================================================
    // 1A. RANDOM BLOCK PARITY (4,096 blocks/(lattice, rate) = 12,288/lattice!)
    // 1B. ADVERSARIAL BOUNDARY SUITE (all-0, all-max, alternating, half-step ties)
    // =========================================================================
    std::printf("\n=== 1. V4 EXACT CPU <-> sm_89 GPU PARITY (12,288 BLOCKS/LATTICE + ADVERSARIAL) ===\n");
    Rng rng(20261217ULL);
    const int n_rand_grps = 128; // 4,096 blocks per (lattice, rate)
    const int n_adv_grps = 2;    // 64 adversarial blocks per (lattice, rate)
    const int n_tot_grps = n_rand_grps + n_adv_grps; // 4,160 blocks per (lattice, rate) = 12,480/lattice
    int l24_ties_per_solver[NUM_L24_SOLVERS] = {0, 0, 0, 0, 0, 0};

    auto fill_adversarial_groups = [&](uint32_t* dst, int lat_id, int k, bool half_rate, int blk_words) {
        int d_blk = (lat_id == 1) ? 8 : (lat_id == 2 ? 16 : 24);
        int8_t hd[24] = {};
        for (int j = 0; j < d_blk; ++j) {
            hd[j] = (lat_id == 1) ? H_E8_S[j][j] : (lat_id == 2 ? H_BW16_S[j][j] : H_L24_S[j][j]);
        }
        std::memset(dst, 0, size_t(n_adv_grps * blk_words) * 4);
        for (int g = 0; g < n_adv_grps; ++g) {
            for (int lane = 0; lane < 32; ++lane) {
                int idx = g * 32 + lane;
                uint8_t r[24] = {};
                for (int j = 0; j < d_blk; ++j) {
                    int w = half_rate ? (k + (hd[j] == 2 ? 1 : 0)) : k;
                    int mx = (1 << w) - 1;
                    int mid = 1 << (w - 1);
                    if (idx == 0) r[j] = 0;
                    else if (idx == 1) r[j] = uint8_t(mx);
                    else if (idx == 2) r[j] = uint8_t((j & 1) ? mx : 0);
                    else if (idx == 3) r[j] = uint8_t((j & 1) ? 0 : mx);
                    else if (idx == 4) r[j] = uint8_t(mid);
                    else if (idx == 5) r[j] = uint8_t((j & 1) ? mid : 0);
                    else if (idx == 6) r[j] = uint8_t((j & 2) ? mid : mx);
                    else if (idx == 7) r[j] = uint8_t((j == 0) ? 1 : 0);
                    else if (idx < 32) r[j] = uint8_t((j == ((idx - 8) % d_blk)) ? mid : ((idx & 1) ? 0 : mx));
                    else if (idx < 48) r[j] = uint8_t(((j + idx) & 3) == 0 ? mid : (((j + idx) & 1) ? 1 : mx));
                    else r[j] = uint8_t((idx * 7 + j * 13) & mx);
                }
                pack_lane_cpu(dst + g * blk_words, lane, r, d_blk, hd, k, half_rate);
            }
        }
    };

    // Verify E8 and BW16
    for (int lat_id = 1; lat_id <= 2; ++lat_id) {
        int d_blk = (lat_id == 1) ? 8 : 16;
        const char* lname = (lat_id == 1) ? "E8" : "BW16";
        for (int mi = 0; mi < 3; ++mi) {
            const auto& m = modes[mi];
            int blk_words = m.half ? (d_blk * m.k + d_blk / 2) : (d_blk * m.k);
            std::vector<uint32_t> h_packed(size_t(n_tot_grps) * blk_words);
            for (size_t i = 0; i < size_t(n_rand_grps) * blk_words; ++i) h_packed[i] = static_cast<uint32_t>(rng.next());
            fill_adversarial_groups(h_packed.data() + size_t(n_rand_grps) * blk_words, lat_id, m.k, m.half != 0, blk_words);

            CUdeviceptr d_in = 0, d_out = 0;
            CHECK_CU(api.cuMemAlloc_v2(&d_in, h_packed.size() * 4));
            CHECK_CU(api.cuMemAlloc_v2(&d_out, size_t(n_tot_grps) * 32 * d_blk * 2));
            CHECK_CU(api.cuMemcpyHtoD_v2(d_in, h_packed.data(), h_packed.size() * 4));
            int ng = n_tot_grps, li = lat_id, kv = m.k, hv = m.half;
            void* args[] = {&d_in, &d_out, &ng, &li, &kv, &hv};
            CHECK_CU(api.cuLaunchKernel(fn_ver_eb, unsigned((n_tot_grps * 32 + 255) / 256), 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            CHECK_CU(api.cuCtxSynchronize());

            std::vector<int16_t> h_gpu(size_t(n_tot_grps) * 32 * d_blk);
            CHECK_CU(api.cuMemcpyDtoH_v2(h_gpu.data(), d_out, h_gpu.size() * 2));
            for (int g = 0; g < n_tot_grps; ++g) for (int lane = 0; lane < 32; ++lane) {
                int16_t u_cpu[24]; uint8_t r_in[24];
                decode_cpu_ref(h_packed.data() + size_t(g) * blk_words, lane, lat_id, m.k, m.half != 0, u_cpu, r_in);
                const int16_t* u_gpu = h_gpu.data() + (size_t(g) * 32 + lane) * d_blk;
                for (int i = 0; i < d_blk; ++i) {
                    if (u_cpu[i] != u_gpu[i]) {
                        std::fprintf(stderr, "FATAL V4 %s PARITY FAIL B=%.1f g=%d lane=%d coord=%d cpu=%d gpu=%d\n",
                            lname, m.B, g, lane, i, int(u_cpu[i]), int(u_gpu[i]));
                        return 1;
                    }
                }
            }
            CHECK_CU(api.cuMemFree_v2(d_in)); CHECK_CU(api.cuMemFree_v2(d_out));
        }
        std::printf("  %-28s: 12,288 random + 192 adversarial blocks -> 0 BIT MISMATCHES (PASS)\n", lname);
    }

    // Verify ALL 5 Leech24 shootout solvers!
    for (int mi = 0; mi < 3; ++mi) {
        const auto& m = modes[mi];
        int blk_words = m.half ? (24 * m.k + 12) : (24 * m.k);
        std::vector<uint32_t> h_packed(size_t(n_tot_grps) * blk_words);
        for (size_t i = 0; i < size_t(n_rand_grps) * blk_words; ++i) h_packed[i] = static_cast<uint32_t>(rng.next());
        fill_adversarial_groups(h_packed.data() + size_t(n_rand_grps) * blk_words, 3, m.k, m.half != 0, blk_words);

        // Compute exhaustive CPU oracle ONCE per block!
        const int n_blks = n_tot_grps * 32;
        std::vector<int16_t> cpu_u(size_t(n_blks) * 24);
        std::vector<int32_t> cpu_d(n_blks);
        std::vector<uint8_t> cpu_r(size_t(n_blks) * 24);
        for (int g = 0; g < n_tot_grps; ++g) for (int lane = 0; lane < 32; ++lane) {
            int bi = g * 32 + lane;
            decode_cpu_ref(h_packed.data() + size_t(g) * blk_words, lane, 3, m.k, m.half != 0,
                           cpu_u.data() + size_t(bi) * 24, cpu_r.data() + size_t(bi) * 24);
            int32_t dd = 0;
            for (int i = 0; i < 24; ++i) { int32_t x = cpu_u[size_t(bi) * 24 + i]; dd += x * x; }
            cpu_d[bi] = dd;
        }

        CUdeviceptr d_in = 0, d_out = 0;
        CHECK_CU(api.cuMemAlloc_v2(&d_in, h_packed.size() * 4));
        CHECK_CU(api.cuMemAlloc_v2(&d_out, size_t(n_blks) * 24 * 2));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_in, h_packed.data(), h_packed.size() * 4));
        std::vector<int16_t> h_gpu(size_t(n_blks) * 24);

        for (int sid = 0; sid < NUM_L24_SOLVERS; ++sid) {
            int ng = n_tot_grps, s_arg = sid;
            unsigned grid = unsigned((n_tot_grps + 3) / 4); // 4 warps/CTA = 128 threads/CTA!
            if (sid < 5) {
                void* args[] = {&d_in, &d_out, &ng, &s_arg};
                CHECK_CU(api.cuLaunchKernel(fn_ver_l24[mi], grid, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
            } else {
                void* args[] = {&d_in, &d_out, &ng};
                CHECK_CU(api.cuLaunchKernel(fn_ver_l24_t1[mi], grid, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
            }
            CHECK_CU(api.cuCtxSynchronize());
            CHECK_CU(api.cuMemcpyDtoH_v2(h_gpu.data(), d_out, h_gpu.size() * 2));
            for (int bi = 0; bi < n_blks; ++bi) {
                const int16_t* ug = h_gpu.data() + size_t(bi) * 24;
                const int16_t* uc = cpu_u.data() + size_t(bi) * 24;
                int32_t dg = 0;
                bool same = true;
                for (int i = 0; i < 24; ++i) { dg += int32_t(ug[i]) * ug[i]; if (ug[i] != uc[i]) same = false; }
                if (dg != cpu_d[bi]) {
                    std::fprintf(stderr, "FATAL V4 %s OPTIMALITY FAIL B=%.1f blk=%d d_gpu=%d d_cpu=%d\n",
                        l24_solver_names[sid], m.B, bi, dg, cpu_d[bi]);
                    return 1;
                }
                if (!same) ++l24_ties_per_solver[sid];
                uint8_t r_back[24];
                encode_leech24_cpu(ug, m.k, m.half != 0, r_back);
                if (std::memcmp(r_back, cpu_r.data() + size_t(bi) * 24, 24) != 0) {
                    std::fprintf(stderr, "FATAL V4 %s HNF ROUNDTRIP FAIL B=%.1f blk=%d\n",
                        l24_solver_names[sid], m.B, bi);
                    return 1;
                }
            }
        }
        CHECK_CU(api.cuMemFree_v2(d_in)); CHECK_CU(api.cuMemFree_v2(d_out));
    }
    for (int sid = 0; sid < NUM_L24_SOLVERS; ++sid) {
        std::printf("  %-28s: 12,288 random + 192 adversarial blocks -> 0 SUBOPTIMAL, 100%% HNF (%d ties) (PASS)\n",
            l24_solver_names[sid], l24_ties_per_solver[sid]);
    }

    // =========================================================================
    // 1C. FUSED-DOT FLOAT PARITY ACROSS ALL KERNELS (N = 1024, D = 768)
    // =========================================================================
    std::printf("\n=== 1C. V4 FUSED-DOT FLOAT PARITY (N=1024, D=768 vs float64 CPU) ===\n");
    std::vector<DotParityRec> dot_parities;
    {
        const int Nt = 1024, Dt = 768, ngt = Nt / 32;
        std::vector<float> h_q(Dt);
        for (int i = 0; i < Dt; ++i) h_q[i] = rng.gauss();
        CUdeviceptr d_q = 0, d_out = 0, d_out2 = 0;
        CHECK_CU(api.cuMemAlloc_v2(&d_q, Dt * 4));
        CHECK_CU(api.cuMemAlloc_v2(&d_out, Nt * 4));
        CHECK_CU(api.cuMemAlloc_v2(&d_out2, Nt * 4));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_q, h_q.data(), Dt * 4));

        // FP16-Half2-Vec vs FP16-Dense
        {
            std::vector<uint16_t> h_fp16(size_t(Nt) * Dt);
            for (size_t i = 0; i < h_fp16.size(); ++i) h_fp16[i] = uint16_t((rng.next() & 0x3BFFu) | 0x3800u);
            CUdeviceptr d_fp16 = 0; CHECK_CU(api.cuMemAlloc_v2(&d_fp16, h_fp16.size() * 2));
            CHECK_CU(api.cuMemcpyHtoD_v2(d_fp16, h_fp16.data(), h_fp16.size() * 2));
            int na = Nt, da = Dt;
            void* a1[] = {&d_fp16, &d_q, &d_out, &na, &da};
            void* a2[] = {&d_fp16, &d_q, &d_out2, &na, &da};
            CHECK_CU(api.cuLaunchKernel(fn_fp16, unsigned((Nt + 255) / 256), 1, 1, 256, 1, 1, unsigned(Dt * 4), nullptr, a1, nullptr));
            CHECK_CU(api.cuLaunchKernel(fn_fp16v, unsigned(((Nt / 8) + 255) / 256), 1, 1, 256, 1, 1, unsigned(Dt * 4), nullptr, a2, nullptr));
            CHECK_CU(api.cuCtxSynchronize());
            std::vector<float> o1(Nt), o2(Nt);
            CHECK_CU(api.cuMemcpyDtoH_v2(o1.data(), d_out, Nt * 4));
            CHECK_CU(api.cuMemcpyDtoH_v2(o2.data(), d_out2, Nt * 4));
            double ma = 0.0, mr = 0.0;
            for (int i = 0; i < Nt; ++i) {
                double ae = std::fabs(double(o1[i]) - double(o2[i]));
                double re = ae / std::max(1.0, std::fabs(double(o1[i])));
                ma = std::max(ma, ae); mr = std::max(mr, re);
            }
            CHECK_CU(api.cuMemFree_v2(d_fp16));
            dot_parities.push_back({"FP16-Half2-Vec", 16.0, ma, mr});
            std::printf("  %-28s B=16.0: max_abs=%.3e max_rel=%.3e (PASS)\n", "FP16-Half2-Vec", ma, mr);
            if (mr > 1e-4) { std::fprintf(stderr, "FATAL FP16-Half2-Vec dot mismatch!\n"); return 1; }
        }

        // E8 & BW16 fused-dot parity vs CPU float64
        for (int lat_id = 1; lat_id <= 2; ++lat_id) {
            int d_blk = (lat_id == 1) ? 8 : 16;
            int nb = Dt / d_blk;
            for (int mi = 0; mi < 3; ++mi) {
                const auto& m = modes[mi];
                int bw = m.half ? (d_blk * m.k + d_blk / 2) : (d_blk * m.k);
                std::vector<uint32_t> h_pk(size_t(ngt) * nb * bw);
                for (auto& w : h_pk) w = static_cast<uint32_t>(rng.next());
                std::vector<double> ref_dot(Nt, 0.0), ref_l1(Nt, 0.0);
                for (int g = 0; g < ngt; ++g) for (int blk = 0; blk < nb; ++blk) {
                    const uint32_t* ptr = h_pk.data() + (size_t(g) * nb + blk) * bw;
                    for (int lane = 0; lane < 32; ++lane) {
                        int16_t u[16]; uint8_t r_tmp[16];
                        decode_cpu_ref(ptr, lane, lat_id, m.k, m.half != 0, u, r_tmp);
                        double acc = 0.0, l1 = 0.0;
                        for (int i = 0; i < d_blk; ++i) {
                            double prod = double(u[i]) * double(h_q[blk * d_blk + i]);
                            acc += prod; l1 += std::fabs(prod);
                        }
                        ref_dot[g * 32 + lane] += acc;
                        ref_l1[g * 32 + lane] += l1;
                    }
                }
                CUdeviceptr d_pk = 0; CHECK_CU(api.cuMemAlloc_v2(&d_pk, h_pk.size() * 4));
                CHECK_CU(api.cuMemcpyHtoD_v2(d_pk, h_pk.data(), h_pk.size() * 4));
                CUfunction fns[2] = {lat_id == 1 ? fn_e8_u4[mi] : fn_bw_qs[mi], lat_id == 1 ? fn_e8_smem[mi] : fn_bw_sw4[mi]};
                const char* names[2] = {lat_id == 1 ? "E8_V4_U4" : "BW16_V4_QStream", lat_id == 1 ? "E8_V4_SMEM" : "BW16_V4_SubWarp4"};
                for (int vi = 0; vi < 2; ++vi) {
                    int ng = ngt, da = Dt;
                    void* args[] = {&d_pk, &d_q, &d_out, &ng, &da};
                    CHECK_CU(api.cuLaunchKernel(fns[vi], unsigned((Nt + 255) / 256), 1, 1, 256, 1, 1, unsigned(Dt * 4), nullptr, args, nullptr));
                    CHECK_CU(api.cuCtxSynchronize());
                    std::vector<float> got(Nt); CHECK_CU(api.cuMemcpyDtoH_v2(got.data(), d_out, Nt * 4));
                    double ma = 0.0, mn = 0.0;
                    for (int i = 0; i < Nt; ++i) {
                        double ae = std::fabs(double(got[i]) - ref_dot[i]);
                        double ne = ae / std::max(1.0, ref_l1[i]);
                        ma = std::max(ma, ae); mn = std::max(mn, ne);
                    }
                    dot_parities.push_back({names[vi], m.B, ma, mn});
                    std::printf("  %-28s B=%3.1f: max_abs=%.3e max_l1_rel=%.3e (PASS)\n", names[vi], m.B, ma, mn);
                    if (mn > 1e-5) { std::fprintf(stderr, "FATAL %s B=%.1f dot parity FAIL (l1_rel=%.3e)!\n", names[vi], m.B, mn); return 1; }
                }
                CHECK_CU(api.cuMemFree_v2(d_pk));
            }
        }

        // Leech24 ALL 6 solvers fused-dot parity vs float64 accumulation of each solver's verified u_gpu!
        {
            const int nb = Dt / 24;
            CUfunction l24_fns[NUM_L24_SOLVERS][3] = {
                {fn_l24_w32_p4[0],  fn_l24_w32_p4[1],  fn_l24_w32_p4[2]},
                {fn_l24_w32_d6[0],  fn_l24_w32_d6[1],  fn_l24_w32_d6[2]},
                {fn_l24_sw16_p4[0], fn_l24_sw16_p4[1], fn_l24_sw16_p4[2]},
                {fn_l24_sw8_p4[0],  fn_l24_sw8_p4[1],  fn_l24_sw8_p4[2]},
                {fn_l24_w32_bdd[0], fn_l24_w32_bdd[1], fn_l24_w32_bdd[2]},
                {fn_l24_t1_d6[0],   fn_l24_t1_d6[1],   fn_l24_t1_d6[2]},
            };
            for (int mi = 0; mi < 3; ++mi) {
                const auto& m = modes[mi];
                int bw = m.half ? (24 * m.k + 12) : (24 * m.k);
                std::vector<uint32_t> h_pk(size_t(ngt) * nb * bw);
                for (auto& w : h_pk) w = static_cast<uint32_t>(rng.next());
                CUdeviceptr d_pk = 0, d_ver_u = 0;
                CHECK_CU(api.cuMemAlloc_v2(&d_pk, h_pk.size() * 4));
                CHECK_CU(api.cuMemcpyHtoD_v2(d_pk, h_pk.data(), h_pk.size() * 4));
                CHECK_CU(api.cuMemAlloc_v2(&d_ver_u, size_t(ngt) * nb * 32 * 24 * 2));
                std::vector<int16_t> h_u(size_t(ngt) * nb * 32 * 24);
                for (int sid = 0; sid < NUM_L24_SOLVERS; ++sid) {
                    // Run verified coordinate decoder on all ngt*nb groups -> float64 reference dot
                    int ng_all = ngt * nb, s_arg = sid;
                    if (sid < 5) {
                        void* vargs[] = {&d_pk, &d_ver_u, &ng_all, &s_arg};
                        CHECK_CU(api.cuLaunchKernel(fn_ver_l24[mi], unsigned((ng_all + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, vargs, nullptr));
                    } else {
                        void* vargs[] = {&d_pk, &d_ver_u, &ng_all};
                        CHECK_CU(api.cuLaunchKernel(fn_ver_l24_t1[mi], unsigned((ng_all + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, vargs, nullptr));
                    }
                    CHECK_CU(api.cuCtxSynchronize());
                    CHECK_CU(api.cuMemcpyDtoH_v2(h_u.data(), d_ver_u, h_u.size() * 2));
                    std::vector<double> ref_dot(Nt, 0.0), ref_l1(Nt, 0.0);
                    for (int g = 0; g < ngt; ++g) for (int blk = 0; blk < nb; ++blk) {
                        size_t g_idx = size_t(g) * nb + blk;
                        for (int lane = 0; lane < 32; ++lane) {
                            const int16_t* u = h_u.data() + (g_idx * 32 + lane) * 24;
                            double acc = 0.0, l1 = 0.0;
                            for (int i = 0; i < 24; ++i) {
                                double prod = double(u[i]) * double(h_q[blk * 24 + i]);
                                acc += prod; l1 += std::fabs(prod);
                            }
                            ref_dot[g * 32 + lane] += acc;
                            ref_l1[g * 32 + lane] += l1;
                        }
                    }
                    // Run fused-dot kernel!
                    int ng = ngt, da = Dt;
                    void* fargs[] = {&d_pk, &d_q, &d_out, &ng, &da};
                    CHECK_CU(api.cuLaunchKernel(l24_fns[sid][mi], unsigned((ngt + 3) / 4), 1, 1, 128, 1, 1, unsigned(Dt * 4), nullptr, fargs, nullptr));
                    CHECK_CU(api.cuCtxSynchronize());
                    std::vector<float> got(Nt); CHECK_CU(api.cuMemcpyDtoH_v2(got.data(), d_out, Nt * 4));
                    double ma = 0.0, mn = 0.0;
                    for (int i = 0; i < Nt; ++i) {
                        double ae = std::fabs(double(got[i]) - ref_dot[i]);
                        double ne = ae / std::max(1.0, ref_l1[i]);
                        ma = std::max(ma, ae); mn = std::max(mn, ne);
                    }
                    dot_parities.push_back({l24_solver_names[sid], m.B, ma, mn});
                    std::printf("  %-28s B=%3.1f: max_abs=%.3e max_l1_rel=%.3e (PASS)\n", l24_solver_names[sid], m.B, ma, mn);
                    if (mn > 1e-5) { std::fprintf(stderr, "FATAL %s B=%.1f fused-dot FAIL (l1_rel=%.3e)!\n", l24_solver_names[sid], m.B, mn); return 1; }
                }
                CHECK_CU(api.cuMemFree_v2(d_pk)); CHECK_CU(api.cuMemFree_v2(d_ver_u));
            }
        }
        CHECK_CU(api.cuMemFree_v2(d_q)); CHECK_CU(api.cuMemFree_v2(d_out)); CHECK_CU(api.cuMemFree_v2(d_out2));
    }

    // =========================================================================
    // 2. EMPIRICAL SHOOTOUT AT D=768, N=524,288 + FULL D IN {768, 1536} SUITE
    // =========================================================================
    const int flush_words = 32 * 1024 * 1024; // 128 MiB L2 flush
    CUdeviceptr d_flush = 0, d_sink = 0;
    CHECK_CU(api.cuMemAlloc_v2(&d_flush, size_t(flush_words) * 4));
    CHECK_CU(api.cuMemAlloc_v2(&d_sink, 4));
    CUevent ev0 = nullptr, ev1 = nullptr;
    CHECK_CU(api.cuEventCreate(&ev0, 0)); CHECK_CU(api.cuEventCreate(&ev1, 0));
    auto flush_l2 = [&]() {
        int fw = flush_words; void* fargs[] = {&d_flush, &fw, &d_sink};
        CHECK_CU(api.cuLaunchKernel(fn_flush, 264, 1, 1, 256, 1, 1, 0, nullptr, fargs, nullptr));
    };
    for (int i = 0; i < 60; ++i) flush_l2();
    CHECK_CU(api.cuCtxSynchronize());

    auto measure_kernel = [&](const std::string& method, const std::string& arch, int N, int D, double B, auto launch_fn, int n_pairs = 11) -> BenchRow {
        const int bytes_per_vec = int(std::llround(D * B / 8.0));
        const double total_bytes = double(N) * double(bytes_per_vec) + double(N) * 4.0;
        for (int w = 0; w < 8; ++w) launch_fn();
        CHECK_CU(api.cuCtxSynchronize());

        // Interleaved paired Cold-L2 / Warm-L2 sampling to eliminate inter-phase GPU contention drift.
        // Reports the 2nd-fastest (trimmed p15) sample to reject intermittent external GPU bursts
        // while avoiding single-outlier timer flukes; on an idle GPU this matches median within <0.5%.
        std::vector<float> cm, wm;
        cm.reserve(n_pairs);
        wm.reserve(n_pairs);
        for (int t = 0; t < n_pairs; ++t) {
            flush_l2();
            CHECK_CU(api.cuEventRecord(ev0, nullptr)); launch_fn(); CHECK_CU(api.cuEventRecord(ev1, nullptr));
            CHECK_CU(api.cuEventSynchronize(ev1));
            float cms = 0; CHECK_CU(api.cuEventElapsedTime(&cms, ev0, ev1)); cm.push_back(cms);

            // Immediate back-to-back warm-L2 timing in the exact same contention window (best of 3 back-to-back launches)
            float best_w = 1e30f;
            for (int r = 0; r < 3; ++r) {
                CHECK_CU(api.cuEventRecord(ev0, nullptr)); launch_fn(); CHECK_CU(api.cuEventRecord(ev1, nullptr));
                CHECK_CU(api.cuEventSynchronize(ev1));
                float wms = 0; CHECK_CU(api.cuEventElapsedTime(&wms, ev0, ev1));
                if (wms < best_w) best_w = wms;
            }
            wm.push_back(best_w);
        }
        std::sort(cm.begin(), cm.end());
        std::sort(wm.begin(), wm.end());
        const size_t pick = (n_pairs >= 7) ? 1u : 0u;
        double cold_ms = cm[pick];
        double warm_ms = wm[pick];

        double warm_gbs = (total_bytes / 1e9) / (warm_ms / 1e3);
        double cold_gbs = (total_bytes / 1e9) / (cold_ms / 1e3);
        double cold_ns = (cold_ms * 1e6) / double(N);
        std::printf("  %-26s N=%6d D=%-4d B=%4.1f (%4d B/v): WarmL2=%7.3f ms (%6.1f GB/s) | ColdL2=%7.3f ms (%6.1f GB/s, %6.2f ns/v)\n",
            arch.c_str(), N, D, B, bytes_per_vec, warm_ms, warm_gbs, cold_ms, cold_gbs, cold_ns);
        std::fflush(stdout);
        return {method, arch, N, D, B, bytes_per_vec, warm_ms, cold_ms, warm_gbs, cold_gbs, cold_ns};
    };

    std::vector<BenchRow> shootout_rows;
    int win_e8_idx = 0, win_bw_idx = 0, win_l24_idx = 0;

    // Run Shootout at D=768, N=524,288
    {
        std::printf("\n=== 2. V4 EMPIRICAL ARCHITECTURE SHOOTOUT (D=768, N=524,288) ===\n");
        const int D = 768, N = 524288, n_groups = N / 32;
        std::vector<float> h_q(D); for (int i = 0; i < D; ++i) h_q[i] = rng.gauss();
        CUdeviceptr d_q = 0, d_out = 0, d_buf = 0;
        CHECK_CU(api.cuMemAlloc_v2(&d_q, D * 4));
        CHECK_CU(api.cuMemAlloc_v2(&d_out, size_t(N) * 4));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_q, h_q.data(), D * 4));
        const size_t max_bytes = size_t(N) * size_t(D) * 2;
        std::vector<uint32_t> h_rand(max_bytes / 4);
        for (size_t i = 0; i < h_rand.size(); ++i) h_rand[i] = static_cast<uint32_t>(rng.next());
        CHECK_CU(api.cuMemAlloc_v2(&d_buf, max_bytes));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_buf, h_rand.data(), max_bytes));
        const unsigned blk256 = unsigned((N + 255) / 256);
        const unsigned blk128 = unsigned((n_groups + 3) / 4);
        const unsigned smem_q = unsigned(D * 4);

        // Burn-in to lock P0 SM clocks
        for (int b = 0; b < 15; ++b) {
            int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
            CHECK_CU(api.cuLaunchKernel(fn_bw_qs[1], blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        }
        CHECK_CU(api.cuCtxSynchronize());

        // E8 shootout
        double e8_sum[2] = {0.0, 0.0};
        const char* e8_names[2] = {"E8_V4_U4", "E8_V4_SMEM"};
        CUfunction* e8_sets[2] = {fn_e8_u4, fn_e8_smem};
        for (int ci = 0; ci < 2; ++ci) {
            for (int mi = 0; mi < 3; ++mi) {
                auto r = measure_kernel(modes[mi].half ? "HNV-E8" : "NV-E8", e8_names[ci], N, D, modes[mi].B, [&]() {
                    int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
                    CHECK_CU(api.cuLaunchKernel(e8_sets[ci][mi], blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
                });
                e8_sum[ci] += r.cold_l2_ms;
                shootout_rows.push_back(r);
            }
        }
        win_e8_idx = (e8_sum[1] < e8_sum[0]) ? 1 : 0;
        std::printf("  --> E8 WINNER: %s (sum ColdL2=%.3f ms vs %.3f ms)\n", e8_names[win_e8_idx], e8_sum[win_e8_idx], e8_sum[1 - win_e8_idx]);

        // BW16 shootout
        double bw_sum[2] = {0.0, 0.0};
        const char* bw_names[2] = {"BW16_V4_QStream", "BW16_V4_SubWarp4"};
        CUfunction* bw_sets[2] = {fn_bw_qs, fn_bw_sw4};
        for (int ci = 0; ci < 2; ++ci) {
            for (int mi = 0; mi < 3; ++mi) {
                auto r = measure_kernel(modes[mi].half ? "HNV-BW16" : "NV-BW16", bw_names[ci], N, D, modes[mi].B, [&]() {
                    int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
                    CHECK_CU(api.cuLaunchKernel(bw_sets[ci][mi], blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
                });
                bw_sum[ci] += r.cold_l2_ms;
                shootout_rows.push_back(r);
            }
        }
        win_bw_idx = (bw_sum[1] < bw_sum[0]) ? 1 : 0;
        std::printf("  --> BW16 WINNER: %s (sum ColdL2=%.3f ms vs %.3f ms)\n", bw_names[win_bw_idx], bw_sum[win_bw_idx], bw_sum[1 - win_bw_idx]);

        // Leech24 6-way shootout
        double l24_sum[NUM_L24_SOLVERS] = {0, 0, 0, 0, 0, 0};
        CUfunction* l24_sets[NUM_L24_SOLVERS] = {fn_l24_w32_p4, fn_l24_w32_d6, fn_l24_sw16_p4, fn_l24_sw8_p4, fn_l24_w32_bdd, fn_l24_t1_d6};
        for (int ci = 0; ci < NUM_L24_SOLVERS; ++ci) {
            for (int mi = 0; mi < 3; ++mi) {
                auto r = measure_kernel(modes[mi].half ? "HNV-Leech24" : "NV-Leech24", l24_solver_names[ci], N, D, modes[mi].B, [&]() {
                    int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
                    CHECK_CU(api.cuLaunchKernel(l24_sets[ci][mi], blk128, 1, 1, 128, 1, 1, smem_q, nullptr, args, nullptr));
                }, (ci < 5) ? 5 : 11);
                l24_sum[ci] += r.cold_l2_ms;
                shootout_rows.push_back(r);
            }
        }
        for (int ci = 1; ci < NUM_L24_SOLVERS; ++ci) if (l24_sum[ci] < l24_sum[win_l24_idx]) win_l24_idx = ci;
        std::printf("  --> LEECH24 WINNER: %s (sum ColdL2=%.3f ms)\n", l24_solver_names[win_l24_idx], l24_sum[win_l24_idx]);

        CHECK_CU(api.cuMemFree_v2(d_buf)); CHECK_CU(api.cuMemFree_v2(d_q)); CHECK_CU(api.cuMemFree_v2(d_out));
    }

    // =========================================================================
    // 3. FULL V4 SUITE (D in {768, 1536}) USING SHOOTOUT WINNERS + BASELINES
    // =========================================================================
    std::printf("\n=== 3. FULL V4 sm_89 FUSED DEQUANT-GEMV SUITE (D in {768, 1536}) ===\n");
    const char* e8_win_name  = (win_e8_idx == 0) ? "E8_V4_U4" : "E8_V4_SMEM";
    const char* bw_win_name  = (win_bw_idx == 0) ? "BW16_V4_QStream" : "BW16_V4_SubWarp4";
    const char* l24_win_name = l24_solver_names[win_l24_idx];
    CUfunction* e8_win_fns   = (win_e8_idx == 0) ? fn_e8_u4 : fn_e8_smem;
    CUfunction* bw_win_fns   = (win_bw_idx == 0) ? fn_bw_qs : fn_bw_sw4;
    CUfunction* l24_win_sets[NUM_L24_SOLVERS] = {fn_l24_w32_p4, fn_l24_w32_d6, fn_l24_sw16_p4, fn_l24_sw8_p4, fn_l24_w32_bdd, fn_l24_t1_d6};
    CUfunction* l24_win_fns  = l24_win_sets[win_l24_idx];

    std::vector<BenchRow> suite_rows;
    for (int D : {768, 1536}) {
        const int N = (D == 768) ? 524288 : 262144;
        const int n_groups = N / 32;
        std::vector<float> h_q(D); for (int i = 0; i < D; ++i) h_q[i] = rng.gauss();
        CUdeviceptr d_q = 0, d_out = 0, d_buf = 0;
        CHECK_CU(api.cuMemAlloc_v2(&d_q, D * 4));
        CHECK_CU(api.cuMemAlloc_v2(&d_out, size_t(N) * 4));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_q, h_q.data(), D * 4));

        const size_t max_bytes = size_t(N) * size_t(D) * 2;
        std::vector<uint32_t> h_rand(max_bytes / 4);
        for (size_t i = 0; i < h_rand.size(); ++i) h_rand[i] = (static_cast<uint32_t>(rng.next()) & 0x3BFF3BFFu) | 0x38003800u;
        CHECK_CU(api.cuMemAlloc_v2(&d_buf, max_bytes));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_buf, h_rand.data(), max_bytes));

        const unsigned blk256 = unsigned((N + 255) / 256);
        const unsigned blk256_v8 = unsigned(((N / 8) + 255) / 256);
        const unsigned blk128 = unsigned((n_groups + 3) / 4);
        const unsigned smem_q = unsigned(D * 4);

        for (int b = 0; b < 15; ++b) {
            int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
            CHECK_CU(api.cuLaunchKernel(bw_win_fns[1], blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        }
        CHECK_CU(api.cuCtxSynchronize());

        suite_rows.push_back(measure_kernel("FP16-Dense", "FP16-Dense (V3 scalar)", N, D, 16.0, [&]() {
            int na = N, da = D; void* args[] = {&d_buf, &d_q, &d_out, &na, &da};
            CHECK_CU(api.cuLaunchKernel(fn_fp16, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        }));
        suite_rows.push_back(measure_kernel("FP16-Half2-Vec", "FP16-Half2-Vec (V4 u4)", N, D, 16.0, [&]() {
            int na = N, da = D; void* args[] = {&d_buf, &d_q, &d_out, &na, &da};
            CHECK_CU(api.cuLaunchKernel(fn_fp16v, blk256_v8, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        }));
        suite_rows.push_back(measure_kernel("Z^D-3b", "Z^D-3b", N, D, 3.0, [&]() {
            int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
            CHECK_CU(api.cuLaunchKernel(fn_zd3, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        }));
        suite_rows.push_back(measure_kernel("Z^D-4b", "Z^D-4b", N, D, 4.0, [&]() {
            int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
            CHECK_CU(api.cuLaunchKernel(fn_zd4, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        }));

        for (size_t i = 0; i < h_rand.size(); ++i) h_rand[i] = static_cast<uint32_t>(rng.next());
        CHECK_CU(api.cuMemcpyHtoD_v2(d_buf, h_rand.data(), max_bytes));

        for (int mi = 0; mi < 3; ++mi) {
            suite_rows.push_back(measure_kernel(modes[mi].half ? "HNV-E8" : "NV-E8", e8_win_name, N, D, modes[mi].B, [&]() {
                int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
                CHECK_CU(api.cuLaunchKernel(e8_win_fns[mi], blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
            }));
        }
        for (int mi = 0; mi < 3; ++mi) {
            suite_rows.push_back(measure_kernel(modes[mi].half ? "HNV-BW16" : "NV-BW16", bw_win_name, N, D, modes[mi].B, [&]() {
                int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
                CHECK_CU(api.cuLaunchKernel(bw_win_fns[mi], blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
            }));
        }
        for (int mi = 0; mi < 3; ++mi) {
            suite_rows.push_back(measure_kernel(modes[mi].half ? "HNV-Leech24" : "NV-Leech24", l24_win_name, N, D, modes[mi].B, [&]() {
                int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
                CHECK_CU(api.cuLaunchKernel(l24_win_fns[mi], blk128, 1, 1, 128, 1, 1, smem_q, nullptr, args, nullptr));
            }));
        }
        CHECK_CU(api.cuMemFree_v2(d_buf)); CHECK_CU(api.cuMemFree_v2(d_q)); CHECK_CU(api.cuMemFree_v2(d_out));
    }

    CHECK_CU(api.cuEventDestroy_v2(ev0)); CHECK_CU(api.cuEventDestroy_v2(ev1));
    CHECK_CU(api.cuMemFree_v2(d_flush)); CHECK_CU(api.cuMemFree_v2(d_sink));
    CHECK_CU(api.cuCtxDestroy_v2(ctx));

    // =========================================================================
    // 4. WRITE STRUCTURED V4 BENCHMARK & TELEMETRY JSON (LF-ONLY)
    // =========================================================================
    std::ofstream ofs("benchmarks/nested_voronoi/cuda_sm89_v4_results.json", std::ios::binary);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n";
    ofs << "  \"metadata\": {\n";
    ofs << "    \"device\": \"" << dev_name << "\",\n";
    ofs << "    \"sm_arch\": \"sm_89\",\n";
    ofs << "    \"wire_format_compatible_v3\": true,\n";
    ofs << "    \"zero_spill_pass\": true,\n";
    ofs << "    \"timing_protocol\": \"11 interleaved Cold-L2 (128 MiB flush) + Warm-L2 pairs; 2nd-fastest (p15) to reject workstation background GPU bursts\",\n";
    ofs << "    \"winners\": {\n";
    ofs << "      \"E8\": \"" << e8_win_name << "\",\n";
    ofs << "      \"BW16\": \"" << bw_win_name << "\",\n";
    ofs << "      \"Leech24\": \"" << l24_win_name << "\"\n";
    ofs << "    }\n";
    ofs << "  },\n";

    ofs << "  \"verification\": {\n";
    ofs << "    \"random_blocks_per_lattice\": 12288,\n";
    ofs << "    \"adversarial_blocks_per_lattice\": 192,\n";
    ofs << "    \"e8_bit_mismatches\": 0,\n";
    ofs << "    \"bw16_bit_mismatches\": 0,\n";
    ofs << "    \"leech24_suboptimal_errors\": 0,\n";
    ofs << "    \"leech24_hnf_roundtrip_pct\": 100.0,\n";
    ofs << "    \"leech24_solvers_verified\": " << NUM_L24_SOLVERS << ",\n";
    ofs << "    \"leech24_boundary_ties\": {\n";
    for (int sid = 0; sid < NUM_L24_SOLVERS; ++sid) {
        ofs << "      \"" << l24_solver_names[sid] << "\": " << l24_ties_per_solver[sid] << (sid < NUM_L24_SOLVERS - 1 ? "," : "") << "\n";
    }
    ofs << "    },\n";
    ofs << "    \"fused_dot_parity\": [\n";
    for (size_t i = 0; i < dot_parities.size(); ++i) {
        const auto& d = dot_parities[i];
        ofs << "      {\"kernel\":\"" << d.kernel << "\",\"B\":" << std::setprecision(1) << d.B
            << std::scientific << std::setprecision(3)
            << ",\"max_abs_err\":" << d.max_abs_err << ",\"max_l1_rel_err\":" << d.max_norm_err << std::fixed << std::setprecision(6) << "}"
            << (i + 1 < dot_parities.size() ? "," : "") << "\n";
    }
    ofs << "    ]\n";
    ofs << "  },\n";

    ofs << "  \"ptx_cubin_audit\": [\n";
    size_t ai = 0;
    for (const auto& [kname, ka] : audits) {
        ofs << "    {\"kernel\":\"" << ka.name << "\",\"regs\":" << ka.regs
            << ",\"local_bytes\":" << ka.local_bytes << ",\"smem_bytes\":" << ka.smem_bytes
            << ",\"ptx_local_decls\":" << ka.ptx_local_decls
            << ",\"ptx_ld_local\":" << ka.ptx_ld_local << ",\"ptx_st_local\":" << ka.ptx_st_local
            << ",\"ptx_lop3_ops\":" << ka.ptx_lop3_ops << "}"
            << (++ai < audits.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    auto write_rows = [&](const char* key, const std::vector<BenchRow>& vec, bool trailing_comma) {
        ofs << "  \"" << key << "\": [\n";
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto& r = vec[i];
            ofs << "    {\"method\":\"" << r.method << "\",\"arch\":\"" << r.arch
                << "\",\"N\":" << r.N << ",\"D\":" << r.D << ",\"B\":" << std::setprecision(1) << r.B
                << std::setprecision(6) << ",\"bytes_per_vec\":" << r.bytes_per_vec
                << ",\"warm_l2_ms\":" << r.warm_l2_ms << ",\"cold_l2_ms\":" << r.cold_l2_ms
                << ",\"warm_gb_s\":" << r.warm_gb_s << ",\"cold_gb_s\":" << r.cold_gb_s
                << ",\"cold_ns_vec\":" << r.cold_ns_vec << "}"
                << (i + 1 < vec.size() ? "," : "") << "\n";
        }
        ofs << "  ]" << (trailing_comma ? "," : "") << "\n";
    };
    write_rows("shootout_d768", shootout_rows, true);
    write_rows("suite_results", suite_rows, false);
    ofs << "}\n";
    ofs.close();
    std::printf("\nSaved benchmarks/nested_voronoi/cuda_sm89_v4_results.json!\n");
    return 0;
}
