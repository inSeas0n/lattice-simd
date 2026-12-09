// V3 Native C++20 Host Driver for Ultimate Zero-Spill Exact-Integer Lattice Kernels on NVIDIA RTX 4070 Ti SUPER (sm_89)
// - V3 E8 (zero-spill registers), V3 BW16 (fused-dot bit-packed), V3 Leech24 (compact 1-thread-per-block D6-filtered)
// - Bit-exact CPU <-> GPU coordinate parity on E8 & BW16, plus exact global Voronoi optimality + 100% HNF roundtrip on Leech24
// - Heavy SM compute burn-in + Warm-L2 and Cold-L2 (128 MiB flush) GDDR6X hardware cuEventElapsedTime benchmarks
// Compile (MSVC):
//   cl /nologo /O2 /std:c++20 /EHsc /W3 /I nested_voronoi/cpu nested_voronoi/cuda/run_lattice_sm89_bench_v3.cpp /Fe:run_lattice_sm89_bench_v3.exe

#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

#define CHECK_CU(call) do { int _rc = (call); if (_rc != 0) { std::fprintf(stderr, "CUDA error %d at %s:%d\n", _rc, __FILE__, __LINE__); std::exit(1); } } while (0)
#define CHECK_NVRTC(call) do { int _rc = (call); if (_rc != 0) { std::fprintf(stderr, "NVRTC error %d at %s:%d\n", _rc, __FILE__, __LINE__); std::exit(1); } } while (0)

struct CudaApi {
    HMODULE h_builtins = nullptr, h_nvrtc = nullptr, h_cuda = nullptr;
    int (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    int (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    int (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    int (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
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

// Exact exhaustive 256-codeword 4-state Leech24 CPU oracle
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

struct GpuBenchRow {
    std::string method; int N; int D; double B; int bytes_per_vec;
    double warm_l2_ms, cold_l2_ms, warm_gb_s, cold_gb_s, cold_ns_vec;
};

} // namespace

int main() {
    CudaApi api;
    api.init();
    CHECK_CU(api.cuInit(0));
    CUdevice dev = 0; CHECK_CU(api.cuDeviceGet(&dev, 0));
    char dev_name[128] = {}; CHECK_CU(api.cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    std::printf("GPU Device: %s\n", dev_name);
    CUcontext ctx = nullptr; CHECK_CU(api.cuCtxCreate_v2(&ctx, 0, dev));

    std::ifstream ifs("nested_voronoi/cuda/lattice_sm89_kernels_v3.cu");
    if (!ifs) { std::fprintf(stderr, "Cannot open lattice_sm89_kernels_v3.cu\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string cu_src = ss.str();

    nvrtcProgram prog = nullptr;
    CHECK_NVRTC(api.nvrtcCreateProgram(&prog, cu_src.c_str(), "lattice_sm89_kernels_v3.cu", 0, nullptr, nullptr));
    const char* opts[] = {"--gpu-architecture=sm_89", "--use_fast_math", "--std=c++17"};
    int comp_rc = api.nvrtcCompileProgram(prog, 3, opts);
    size_t log_sz = 0; api.nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) { std::string log(log_sz, '\0'); api.nvrtcGetProgramLog(prog, log.data()); std::printf("NVRTC log:\n%s\n", log.c_str()); }
    if (comp_rc != 0) { std::fprintf(stderr, "NVRTC compile failed rc=%d\n", comp_rc); return 1; }

    size_t cubin_sz = 0; CHECK_NVRTC(api.nvrtcGetCUBINSize(prog, &cubin_sz));
    std::vector<char> cubin(cubin_sz); CHECK_NVRTC(api.nvrtcGetCUBIN(prog, cubin.data()));
    CHECK_NVRTC(api.nvrtcDestroyProgram(&prog));
    std::printf("Compiled V3 Ultimate Zero-Spill sm_89 CUBIN successfully (%zu bytes)!\n", cubin_sz);

    CUmodule mod = nullptr; CHECK_CU(api.cuModuleLoadData(&mod, cubin.data()));
    auto get_fn = [&](const char* name) -> CUfunction {
        CUfunction f = nullptr; CHECK_CU(api.cuModuleGetFunction(&f, mod, name)); return f;
    };
    CUfunction fn_flush = get_fn("kernel_flush_l2");
    CUfunction fn_fp16  = get_fn("kernel_fp16_scan");
    CUfunction fn_zd3   = get_fn("kernel_zd_3b");
    CUfunction fn_zd4   = get_fn("kernel_zd_4b");
    CUfunction fn_e8_25 = get_fn("kernel_e8_k2_h1");
    CUfunction fn_e8_30 = get_fn("kernel_e8_k3_h0");
    CUfunction fn_e8_35 = get_fn("kernel_e8_k3_h1");
    CUfunction fn_bw_25 = get_fn("kernel_bw16_k2_h1");
    CUfunction fn_bw_30 = get_fn("kernel_bw16_k3_h0");
    CUfunction fn_bw_35 = get_fn("kernel_bw16_k3_h1");
    CUfunction fn_l2_25 = get_fn("kernel_leech24_k2_h1");
    CUfunction fn_l2_30 = get_fn("kernel_leech24_k3_h0");
    CUfunction fn_l2_35 = get_fn("kernel_leech24_k3_h1");
    CUfunction fn_ver   = get_fn("kernel_verify_v3");

    // 1. BIT-EXACT CPU <-> V3 GPU PARITY & VORONOI OPTIMALITY + HNF ROUNDTRIP CHECK
    std::printf("\n=== 1. V3 CPU <-> sm_89 GPU PARITY, VORONOI OPTIMALITY & HNF ROUNDTRIP CHECK ===\n");
    Rng rng(20261208ULL);
    {
        const int n_grps = 32; // 1,024 blocks per (lattice, rate)
        struct Mode { int k; int half; double B; };
        const Mode modes[] = {{2, 1, 2.5}, {3, 0, 3.0}, {3, 1, 3.5}};
        for (int lat_id = 1; lat_id <= 3; ++lat_id) {
            int d_blk = (lat_id == 1) ? 8 : (lat_id == 2 ? 16 : 24);
            const char* lname = (lat_id == 1) ? "E8" : (lat_id == 2 ? "BW16" : "Leech24");
            int total_ties = 0;
            for (const auto& m : modes) {
                int blk_words = m.half ? (d_blk * m.k + d_blk / 2) : (d_blk * m.k);
                std::vector<uint32_t> h_packed(n_grps * blk_words);
                for (auto& w : h_packed) w = static_cast<uint32_t>(rng.next());
                CUdeviceptr d_in = 0, d_out = 0;
                CHECK_CU(api.cuMemAlloc_v2(&d_in, h_packed.size() * 4));
                CHECK_CU(api.cuMemAlloc_v2(&d_out, size_t(n_grps * 32 * d_blk) * 2));
                CHECK_CU(api.cuMemcpyHtoD_v2(d_in, h_packed.data(), h_packed.size() * 4));
                int ng = n_grps, li = lat_id, kv = m.k, hv = m.half;
                void* args[] = {&d_in, &d_out, &ng, &li, &kv, &hv};
                CHECK_CU(api.cuLaunchKernel(fn_ver, (n_grps * 32 + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
                CHECK_CU(api.cuCtxSynchronize());

                std::vector<int16_t> h_gpu(n_grps * 32 * d_blk);
                CHECK_CU(api.cuMemcpyDtoH_v2(h_gpu.data(), d_out, h_gpu.size() * 2));
                for (int g = 0; g < n_grps; ++g) for (int lane = 0; lane < 32; ++lane) {
                    int16_t u_cpu[24]; uint8_t r_in[24];
                    decode_cpu_ref(h_packed.data() + g * blk_words, lane, lat_id, m.k, m.half != 0, u_cpu, r_in);
                    int tid = g * 32 + lane;
                    const int16_t* u_gpu = h_gpu.data() + tid * d_blk;
                    bool same = true;
                    for (int i = 0; i < d_blk; ++i) if (u_cpu[i] != u_gpu[i]) { same = false; break; }
                    if (!same) {
                        if (lat_id != 3) {
                            std::fprintf(stderr, "FATAL V3 GPU PARITY FAIL: %s B=%.1f g=%d lane=%d\n", lname, m.B, g, lane);
                            return 1;
                        }
                        int32_t d_gpu = 0, d_cpu = 0;
                        for (int i = 0; i < 24; ++i) { d_gpu += int32_t(u_gpu[i]) * u_gpu[i]; d_cpu += int32_t(u_cpu[i]) * u_cpu[i]; }
                        if (d_gpu != d_cpu) {
                            std::fprintf(stderr, "FATAL V3 LEECH24 NON-TIE OPTIMALITY FAIL: B=%.1f g=%d lane=%d d_gpu=%d d_cpu=%d\n", m.B, g, lane, d_gpu, d_cpu);
                            return 1;
                        }
                        ++total_ties;
                    }
                    if (lat_id == 3) {
                        uint8_t r_back[24]; encode_leech24_cpu(u_gpu, m.k, m.half != 0, r_back);
                        if (std::memcmp(r_back, r_in, 24) != 0) {
                            std::fprintf(stderr, "FATAL V3 LEECH24 HNF ROUNDTRIP FAIL: B=%.1f g=%d lane=%d\n", m.B, g, lane);
                            return 1;
                        }
                    }
                }
                CHECK_CU(api.cuMemFree_v2(d_in)); CHECK_CU(api.cuMemFree_v2(d_out));
            }
            if (lat_id != 3) {
                std::printf("  %-8s across B in {2.5, 3.0, 3.5} (3,072 blocks): 0 BIT MISMATCHES (100%% EXACT CPU<->GPU PARITY!)\n", lname);
            } else {
                std::printf("  %-8s across B in {2.5, 3.0, 3.5} (3,072 blocks): 0 SUBOPTIMAL ERRORS, 100%% HNF ROUNDTRIP (%d equal-norm Voronoi boundary ties)\n", lname, total_ties);
            }
        }
    }

    // 2. P0 BOOST-CLOCK PRE-LOCK + WARM-L2 / COLD-L2 (128 MiB FLUSH) BENCHMARK
    std::printf("\n=== 2. RTX 4070 Ti SUPER (sm_89) V3 ULTIMATE ZERO-SPILL FUSED DEQUANT-GEMV BENCHMARK ===\n");
    const int flush_words = 32 * 1024 * 1024; // 128 MiB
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

    std::vector<GpuBenchRow> rows;
    for (int D : {768, 1536}) {
        const int N = (D == 768) ? 524288 : 262144;
        const int n_groups = N / 32;
        std::vector<float> h_q(D); for (int i = 0; i < D; ++i) h_q[i] = rng.gauss();
        CUdeviceptr d_q = 0, d_out = 0;
        CHECK_CU(api.cuMemAlloc_v2(&d_q, D * 4)); CHECK_CU(api.cuMemAlloc_v2(&d_out, size_t(N) * 4));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_q, h_q.data(), D * 4));

        const size_t max_bytes = size_t(N) * size_t(D) * 2;
        std::vector<uint32_t> h_rand(max_bytes / 4);
        for (size_t i = 0; i < h_rand.size(); ++i) h_rand[i] = (static_cast<uint32_t>(rng.next()) & 0x3BFF3BFFu) | 0x38003800u;
        CUdeviceptr d_buf = 0; CHECK_CU(api.cuMemAlloc_v2(&d_buf, max_bytes));
        CHECK_CU(api.cuMemcpyHtoD_v2(d_buf, h_rand.data(), max_bytes));

        const unsigned blk256 = unsigned((N + 255) / 256);
        const unsigned smem_q = unsigned(D * 4);

        // Compute burn-in to lock P0 SM clocks
        for (int b = 0; b < 15; ++b) {
            int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
            CHECK_CU(api.cuLaunchKernel(fn_bw_30, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        }
        CHECK_CU(api.cuCtxSynchronize());

        auto run_bench = [&](const std::string& name, double B, auto launch_fn) {
            const int bytes_per_vec = int(std::llround(D * B / 8.0));
            const double total_bytes = double(N) * double(bytes_per_vec) + double(N) * 4.0;
            for (int w = 0; w < 15; ++w) launch_fn();
            CHECK_CU(api.cuCtxSynchronize());

            std::vector<float> wm;
            for (int t = 0; t < 7; ++t) {
                CHECK_CU(api.cuEventRecord(ev0, nullptr)); launch_fn(); CHECK_CU(api.cuEventRecord(ev1, nullptr));
                CHECK_CU(api.cuEventSynchronize(ev1));
                float ms = 0; CHECK_CU(api.cuEventElapsedTime(&ms, ev0, ev1)); wm.push_back(ms);
            }
            std::sort(wm.begin(), wm.end());
            double warm_ms = wm[3];

            std::vector<float> cm;
            for (int t = 0; t < 5; ++t) {
                flush_l2();
                CHECK_CU(api.cuEventRecord(ev0, nullptr)); launch_fn(); CHECK_CU(api.cuEventRecord(ev1, nullptr));
                CHECK_CU(api.cuEventSynchronize(ev1));
                float ms = 0; CHECK_CU(api.cuEventElapsedTime(&ms, ev0, ev1)); cm.push_back(ms);
            }
            std::sort(cm.begin(), cm.end());
            double cold_ms = cm[2];

            double warm_gbs = (total_bytes / 1e9) / (warm_ms / 1e3);
            double cold_gbs = (total_bytes / 1e9) / (cold_ms / 1e3);
            double cold_ns = (cold_ms * 1e6) / double(N);
            rows.push_back({name, N, D, B, bytes_per_vec, warm_ms, cold_ms, warm_gbs, cold_gbs, cold_ns});
            std::printf("  %-12s N=%6d D=%-4d B=%4.1f (%4d B/v): WarmL2=%6.3f ms (%5.1f GB/s) | ColdL2=%6.3f ms (%5.1f GB/s, %5.2f ns/v)\n",
                name.c_str(), N, D, B, bytes_per_vec, warm_ms, warm_gbs, cold_ms, cold_gbs, cold_ns);
            std::fflush(stdout);
        };

        run_bench("FP16-Dense", 16.0, [&]() {
            int na = N, da = D; void* args[] = {&d_buf, &d_q, &d_out, &na, &da};
            CHECK_CU(api.cuLaunchKernel(fn_fp16, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        });
        run_bench("Z^D-3b", 3.0, [&]() {
            int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
            CHECK_CU(api.cuLaunchKernel(fn_zd3, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        });
        run_bench("Z^D-4b", 4.0, [&]() {
            int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
            CHECK_CU(api.cuLaunchKernel(fn_zd4, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
        });

        for (size_t i = 0; i < h_rand.size(); ++i) h_rand[i] = static_cast<uint32_t>(rng.next());
        CHECK_CU(api.cuMemcpyHtoD_v2(d_buf, h_rand.data(), max_bytes));

        struct Cfg { const char* name; CUfunction fn; double B; };
        const Cfg cfgs[] = {
            {"HNV-E8",      fn_e8_25, 2.5},
            {"NV-E8",       fn_e8_30, 3.0},
            {"HNV-E8",      fn_e8_35, 3.5},
            {"HNV-BW16",    fn_bw_25, 2.5},
            {"NV-BW16",     fn_bw_30, 3.0},
            {"HNV-BW16",    fn_bw_35, 3.5},
            {"HNV-Leech24", fn_l2_25, 2.5},
            {"NV-Leech24",  fn_l2_30, 3.0},
            {"HNV-Leech24", fn_l2_35, 3.5},
        };
        for (const auto& c : cfgs) {
            run_bench(c.name, c.B, [&]() {
                int ng = n_groups, da = D; void* args[] = {&d_buf, &d_q, &d_out, &ng, &da};
                CHECK_CU(api.cuLaunchKernel(c.fn, blk256, 1, 1, 256, 1, 1, smem_q, nullptr, args, nullptr));
            });
        }
        CHECK_CU(api.cuMemFree_v2(d_buf)); CHECK_CU(api.cuMemFree_v2(d_q)); CHECK_CU(api.cuMemFree_v2(d_out));
    }

    CHECK_CU(api.cuEventDestroy_v2(ev0)); CHECK_CU(api.cuEventDestroy_v2(ev1));
    CHECK_CU(api.cuMemFree_v2(d_flush)); CHECK_CU(api.cuMemFree_v2(d_sink));
    CHECK_CU(api.cuCtxDestroy_v2(ctx));

    std::ofstream ofs("benchmarks/nested_voronoi/cuda_sm89_v3_results.json");
    ofs << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "  {\"method\":\"" << r.method << "\",\"N\":" << r.N << ",\"D\":" << r.D << ",\"B\":" << r.B
            << ",\"bytes_per_vec\":" << r.bytes_per_vec
            << ",\"warm_l2_ms\":" << r.warm_l2_ms << ",\"cold_l2_ms\":" << r.cold_l2_ms
            << ",\"warm_gb_s\":" << r.warm_gb_s << ",\"cold_gb_s\":" << r.cold_gb_s
            << ",\"cold_ns_vec\":" << r.cold_ns_vec << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    ofs << "]\n";
    ofs.close();
    std::printf("\nSaved V3 Ultimate Zero-Spill sm_89 CUDA benchmark JSON!\n");
    return 0;
}
