"""Pillar 3 (v4): Native RTX 4070 Ti SUPER (sm_89) NVRTC CUDA `lop3.b32` Benchmarks & Parity Suite.

Dynamically compiles our Z3-proved evolutionary `lop3.b32` circuits from `alien_superopt_results.json`
into native `sm_89` SASS via Ollama NVRTC 13.0 + `nvcuda.dll` (zero external `nvcc` required!):
  - K1: Superoptimized bit-sliced `lop3.b32` vs textbook XOR2 for:
        * H6_parity    ( 6 lop3 vs 18 XOR2, 3.00x fewer ops, depth 2)
        * G24_parity   (21 lop3 vs 72 XOR2, 3.43x fewer ops, depth 5)
        * G24_syndrome (28 ops  vs 84 XOR2, 3.00x fewer ops, depth 6)
        Measured BOTH at compute-bound SM peak (Tcw/s) and Cold-L2 GDDR6X streaming!
  - K2: Golay G24 Bounded-Distance Decoders (EXHAUSTIVELY verified across all 4,096 syndromes!):
        * K2-A: 100% Branchless, Zero-LUT, Pure-Register `lop3.b32` Bit-Sliced BDD (32 cw/thread,
                with zero-cost folded P/P^T sign-bit negation inside first-layer CSA `lop3` imm8 + CSE!)
        * K2-B: 16 KiB Shared-Memory Syndrome-LUT GPU BDD (1 cw/thread, exact 4096-entry LUT)
  - K3: GPU Sub-Bit & 1-Bit Golay Inner-Product FastScan (N = 1,048,576 vectors, D = 768,
        100% coalesced SoA, 20 P0 boost warmups, 128 MiB Cold-L2 GDDR6X flush, `cuEventElapsedTime`):
        * FP16-Dense          (1536 B/vec, 1610.6 MiB)
        * RaBitQ-1.0b         (  96 B/vec,  100.7 MiB)
        * Golay-[24,8,8] 0.33b(  32 B/vec,   33.6 MiB, direct 16 KiB half[32][256] block LUT!)
        * Golay-G24 0.50b     (  48 B/vec,   50.3 MiB, 8 KiB G24 parity + 12 KiB nibble LUT!)
        * 2xGolay 1.00b       (  96 B/vec,  100.7 MiB, shared 20 KiB LUT, beats RaBitQ +0.59 dB!)

Saves `golay_lop3_sm89_results.json` and emits `golay_lop3_sm89.cu` for full reproducibility.
"""
from __future__ import annotations

import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "alien_silicon"
SUPEROPT_JSON = BENCH_DIR / "alien_superopt_results.json"
GFNI_CFG_JSON = BENCH_DIR / "gfni_constants.json"
CU_OUT = OUT_DIR / "golay_lop3_sm89.cu"
JSON_OUT = BENCH_DIR / "golay_lop3_sm89_results.json"


# ============================================================================
# 1. NATIVE NVRTC 13.0 + nvcuda.dll DRIVER WITH cuEventElapsedTime & L2 FLUSH
# ============================================================================

class NvrtcCudaDriver:
    def __init__(self, cu_source: str, name: str = "golay_lop3_sm89.cu") -> None:
        cuda_dir = os.path.join(
            os.environ["LOCALAPPDATA"], "Programs", "Ollama", "lib", "ollama", "cuda_v13"
        )
        os.environ["PATH"] = cuda_dir + os.pathsep + os.environ.get("PATH", "")
        self.builtins = ctypes.CDLL(os.path.join(cuda_dir, "nvrtc-builtins64_130.dll"))
        self.nvrtc = ctypes.CDLL(os.path.join(cuda_dir, "nvrtc64_130_0.dll"))
        self.cuda = ctypes.CDLL(r"C:\Windows\System32\nvcuda.dll")

        self._check_cu(self.cuda.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._check_cu(self.cuda.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        dev_name = ctypes.create_string_buffer(256)
        self._check_cu(self.cuda.cuDeviceGetName(dev_name, 256, self.dev), "cuDeviceGetName")
        self.device_name = dev_name.value.decode("utf-8", "replace")

        self.ctx = ctypes.c_void_p()
        self._check_cu(
            self.cuda.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2"
        )

        prog = ctypes.c_void_p()
        src_bytes = cu_source.encode("utf-8")
        self._check_nvrtc(
            self.nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), src_bytes, name.encode("utf-8"), 0, None, None
            ),
            "nvrtcCreateProgram",
        )
        # Per windows-native-simd-cuda.md: pass --gpu-architecture=sm_89, omit -O3
        opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=sm_89")
        t0 = time.perf_counter()
        rc = self.nvrtc.nvrtcCompileProgram(prog, 1, opts)
        self.compile_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            log_sz = ctypes.c_size_t(0)
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(log_sz.value + 1)
            self.nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"NVRTC compile failed rc={rc}:\n{buf.value.decode('utf-8', 'replace')}")

        cubin_sz = ctypes.c_size_t(0)
        self._check_nvrtc(self.nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)), "GetCUBINSize")
        cubin = ctypes.create_string_buffer(cubin_sz.value)
        self._check_nvrtc(self.nvrtc.nvrtcGetCUBIN(prog, cubin), "GetCUBIN")
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.mod = ctypes.c_void_p()
        self._check_cu(self.cuda.cuModuleLoadData(ctypes.byref(self.mod), cubin), "cuModuleLoadData")
        self.cubin_bytes = cubin_sz.value

        # Create timing events
        self.ev_start = ctypes.c_void_p()
        self.ev_stop = ctypes.c_void_p()
        self._check_cu(self.cuda.cuEventCreate(ctypes.byref(self.ev_start), 0), "cuEventCreate")
        self._check_cu(self.cuda.cuEventCreate(ctypes.byref(self.ev_stop), 0), "cuEventCreate")

    def _check_cu(self, rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA error in {name}: rc={rc}")

    def _check_nvrtc(self, rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"NVRTC error in {name}: rc={rc}")

    def get_func(self, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self._check_cu(
            self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8")),
            f"cuModuleGetFunction({name})",
        )
        return fn

    def alloc_htod(self, arr: np.ndarray) -> ctypes.c_uint64:
        arr_c = np.ascontiguousarray(arr)
        dptr = ctypes.c_uint64(0)
        self._check_cu(self.cuda.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(arr_c.nbytes)), "cuMemAlloc")
        self._check_cu(
            self.cuda.cuMemcpyHtoD_v2(dptr, arr_c.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(arr_c.nbytes)),
            "cuMemcpyHtoD",
        )
        return dptr

    def alloc_empty(self, nbytes: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64(0)
        self._check_cu(self.cuda.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(nbytes)), "cuMemAlloc")
        return dptr

    def dtoh(self, dptr: ctypes.c_uint64, arr: np.ndarray) -> None:
        self._check_cu(
            self.cuda.cuMemcpyDtoH_v2(arr.ctypes.data_as(ctypes.c_void_p), dptr, ctypes.c_size_t(arr.nbytes)),
            "cuMemcpyDtoH",
        )

    def free(self, dptr: ctypes.c_uint64) -> None:
        if dptr.value:
            self.cuda.cuMemFree_v2(dptr)
            dptr.value = 0

    def launch(self, fn: ctypes.c_void_p, grid_x: int, block_x: int, args: list, smem_bytes: int = 0) -> None:
        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check_cu(
            self.cuda.cuLaunchKernel(
                fn, grid_x, 1, 1, block_x, 1, 1, smem_bytes, None, arg_ptrs, None
            ),
            "cuLaunchKernel",
        )
        self._check_cu(self.cuda.cuCtxSynchronize(), "cuCtxSynchronize")

    def time_kernel_ms(
        self,
        fn: ctypes.c_void_p,
        grid_x: int,
        block_x: int,
        args: list,
        *,
        smem_bytes: int = 0,
        warmups: int = 20,
        reps: int = 9,
        flush_fn: ctypes.c_void_p | None = None,
        flush_args: list | None = None,
        flush_grid: int = 0,
    ) -> float:
        """20 P0 boost warmups + optional 128 MiB Cold-L2 flush before EVERY timed launch -> median ms."""
        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        f_ptrs = (
            (ctypes.c_void_p * len(flush_args))(*[ctypes.addressof(a) for a in flush_args])
            if flush_args is not None
            else None
        )
        for _ in range(warmups):
            self._check_cu(
                self.cuda.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, smem_bytes, None, arg_ptrs, None),
                "warmup",
            )
        self._check_cu(self.cuda.cuCtxSynchronize(), "warmup sync")

        times: list[float] = []
        for _ in range(reps):
            if flush_fn is not None and f_ptrs is not None:
                self._check_cu(
                    self.cuda.cuLaunchKernel(flush_fn, flush_grid, 1, 1, 256, 1, 1, 0, None, f_ptrs, None),
                    "l2 flush",
                )
            self._check_cu(self.cuda.cuEventRecord(self.ev_start, None), "ev_start")
            self._check_cu(
                self.cuda.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, smem_bytes, None, arg_ptrs, None),
                "timed launch",
            )
            self._check_cu(self.cuda.cuEventRecord(self.ev_stop, None), "ev_stop")
            self._check_cu(self.cuda.cuEventSynchronize(self.ev_stop), "ev_sync")
            ms = ctypes.c_float(0.0)
            self._check_cu(self.cuda.cuEventElapsedTime(ctypes.byref(ms), self.ev_start, self.ev_stop), "elapsed")
            times.append(float(ms.value))
        times.sort()
        return times[len(times) // 2]


# ============================================================================
# 2. LOP3 TRUTH-TABLE FOLDING & ZERO-NOT CSA BDD CODEGEN
# ============================================================================

def fold_lop3_imm8(imm8: int, flip_a: int, flip_b: int, flip_c: int) -> int:
    """Fold input bit inversions (a^fa, b^fb, c^fc) directly into the 8-bit lop3.b32 imm8 (0 extra ops!)."""
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                ia = a ^ flip_a
                ib = b ^ flip_b
                ic = c ^ flip_c
                bit = (imm8 >> (4 * ia + 2 * ib + ic)) & 1
                out |= bit << (4 * a + 2 * b + c)
    return out


def emit_linear_slp_fn(fn_name: str, slp: dict, n_in: int, n_out: int) -> str:
    gates = slp["gates"]
    out_w = slp["output_wires"]
    lines = [
        f"__device__ __forceinline__ void {fn_name}(const uint32_t x[{n_in}], uint32_t y[{n_out}]) {{",
        f"    uint32_t w[{n_in + len(gates)}];",
        "    #pragma unroll",
        f"    for (int i = 0; i < {n_in}; ++i) w[i] = x[i];",
    ]
    for idx, (a, b, c) in enumerate(gates):
        wid = n_in + idx
        if c < 0:
            lines.append(f"    w[{wid}] = w[{a}] ^ w[{b}];")
        else:
            lines.append(f"    w[{wid}] = lop3_imm<0x96>(w[{a}], w[{b}], w[{c}]);")
    for oidx, ow in enumerate(out_w):
        lines.append(f"    y[{oidx}] = w[{ow}];")
    lines.append("}")
    return "\n".join(lines)


def emit_naive_linear_fn(fn_name: str, rows_mask: list[int], n_in: int, n_out: int) -> str:
    lines = [f"__device__ __forceinline__ void {fn_name}(const uint32_t x[{n_in}], uint32_t y[{n_out}]) {{"]
    for oi, mask in enumerate(rows_mask):
        bits = [i for i in range(n_in) if (mask >> i) & 1]
        expr = " ^ ".join(f"x[{b}]" for b in bits) if bits else "0u"
        lines.append(f"    y[{oi}] = {expr};")
    lines.append("}")
    return "\n".join(lines)


def emit_csa_le3_fn(csa: dict) -> str:
    gates = csa["gates"]
    le3_w = csa["le3_wire"]
    lines = [
        "__device__ __forceinline__ uint32_t csa_popcnt12_le3(const uint32_t x[12]) {",
        "    uint32_t w[32];",
        "    #pragma unroll",
        "    for (int i = 0; i < 12; ++i) w[i] = x[i];",
    ]
    for idx in range(le3_w - 12 + 1):
        g = gates[idx]
        wid = 12 + idx
        lines.append(f"    w[{wid}] = lop3_imm<0x{g['imm8']:02X}>(w[{g['a']}], w[{g['b']}], w[{g['c']}]);")
    lines.append(f"    return w[{le3_w}];")
    lines.append("}")
    return "\n".join(lines)


def emit_folded_row_probes(
    prefix: str, src_var: str, rows: list[int], csa: dict
) -> tuple[str, int, int]:
    """Emit all 12 folded-sign `csa_popcnt12_le2(src ^ rows[r])` probes with automatic CSE on layer-1 triplets!"""
    gates = csa["gates"]
    le2_w = csa["le2_wire"]
    cse_map: dict[tuple[int, int, int, int], str] = {}
    lines: list[str] = []
    cse_hits = 0
    total_ops = 0

    for r, rmask in enumerate(rows):
        local_w: dict[int, str] = {}
        # Layer 1: gates 0..7 read directly from input wires 0..11! Fold row flip bits into imm8!
        for idx in range(8):
            g = gates[idx]
            a, b, c, imm = g["a"], g["b"], g["c"], g["imm8"]
            fa = (rmask >> a) & 1
            fb = (rmask >> b) & 1
            fc = (rmask >> c) & 1
            fimm = fold_lop3_imm8(imm, fa, fb, fc)
            key = (a, b, c, fimm)
            if key in cse_map:
                local_w[12 + idx] = cse_map[key]
                cse_hits += 1
            else:
                vname = f"{prefix}_c{len(cse_map)}"
                cse_map[key] = vname
                local_w[12 + idx] = vname
                lines.append(
                    f"    uint32_t {vname} = lop3_imm<0x{fimm:02X}>({src_var}[{a}], {src_var}[{b}], {src_var}[{c}]);"
                )
                total_ops += 1
        # Remaining gates (8..len(gates)-1) operate on internal wires >= 12 (skipping le3-only gate 16!)
        for idx in range(8, len(gates)):
            g = gates[idx]
            if g["name"] == "le3":
                continue
            wid = 12 + idx
            wa = local_w[g["a"]]
            wb = local_w[g["b"]]
            wc = local_w[g["c"]] if g["c"] >= 12 else f"{src_var}[{g['c']}]"
            vname = f"{prefix}_r{r}_{g['name']}"
            local_w[wid] = vname
            lines.append(f"    uint32_t {vname} = lop3_imm<0x{g['imm8']:02X}>({wa}, {wb}, {wc});")
            total_ops += 1
        lines.append(f"    uint32_t {prefix}_hit_{r} = {local_w[le2_w]};")
    return "\n".join(lines), total_ops, cse_hits


def build_cuda_source(sup: dict, cfg: dict) -> tuple[str, dict]:
    _ = cfg["P_rows_12"]
    _ = cfg["PT_rows_12"]
    # H6 parity matrix rows (6x6 over F2)
    # In F4: d3 = a + w*b + w*c, d4 = w*a + b + w*c, d5 = w*a + w*b + c; w*(x0,x1) = (x1, x0^x1)
    # Wait: let's match exact H6_parity matrix from superopt_alien_isa.py!
    # Reconstruct exact row masks from the Z3-proved H6_parity SLP on unit vectors:
    def eval_slp_unit(slp: dict, n_in: int, n_out: int) -> list[int]:
        masks = [0] * n_out
        for i in range(n_in):
            w = [1 if j == i else 0 for j in range(n_in)]
            for a, b, c in slp["gates"]:
                w.append(w[a] ^ w[b] if c < 0 else (w[a] ^ w[b] ^ w[c]))
            for oi, ow in enumerate(slp["output_wires"]):
                if w[ow]:
                    masks[oi] |= 1 << i
        return masks

    h6_masks = eval_slp_unit(sup["slp_lop3"]["H6_parity"], 6, 6)
    g24_pt_masks = eval_slp_unit(sup["slp_lop3"]["G24_parity_PT"], 12, 12)
    g24_syn_masks = eval_slp_unit(sup["slp_lop3"]["G24_syndrome"], 24, 12)

    fn_h6_slp = emit_linear_slp_fn("h6_par_lop3", sup["slp_lop3"]["H6_parity"], 6, 6)
    fn_h6_naive = emit_naive_linear_fn("h6_par_naive", h6_masks, 6, 6)
    fn_g24_par_slp = emit_linear_slp_fn("g24_par_lop3", sup["slp_lop3"]["G24_parity_PT"], 12, 12)
    fn_g24_par_naive = emit_naive_linear_fn("g24_par_naive", g24_pt_masks, 12, 12)
    fn_g24_dual_slp = emit_linear_slp_fn("g24_dual_lop3", sup["slp_lop3"]["G24_dual_P"], 12, 12)
    fn_g24_syn_slp = emit_linear_slp_fn("g24_syn_lop3", sup["slp_lop3"]["G24_syndrome"], 24, 12)
    fn_g24_syn_naive = emit_naive_linear_fn("g24_syn_naive", g24_syn_masks, 24, 12)
    fn_csa_le3 = emit_csa_le3_fn(sup["csa_popcnt12_lop3"])

    # Note: in systematic G24, syndrome s1 = rL * P^T ^ rR (so column i of left half = PT_rows[i]!)
    # Wait! Verify carefully: in superopt_alien_isa.py, `G24_syndrome` uses H_sys = [P^T | I_12]!
    # Let's check exact left/right columns directly from `g24_syn_masks` so there is ZERO ambiguity!
    col_L = [0] * 12
    for i in range(12):
        for o in range(12):
            if (g24_syn_masks[o] >> i) & 1:
                col_L[i] |= 1 << o
    # Verify dual map: g24_dual_lop3(col_L[i]) == (1 << i)!
    dual_masks = eval_slp_unit(sup["slp_lop3"]["G24_dual_P"], 12, 12)
    col_R_dual = [0] * 12
    for j in range(12):
        for o in range(12):
            if (dual_masks[o] >> j) & 1:
                col_R_dual[j] |= 1 << o
    # Sanity assert in Python before emitting CUDA!
    for i in range(12):
        s = col_L[i]
        d = 0
        for o in range(12):
            if (s & dual_masks[o]).bit_count() & 1:
                d |= 1 << o
        assert d == (1 << i), f"Dual mismatch at {i}: got {d:03x}"

    probes_L_code, ops_L, cse_L = emit_folded_row_probes("pL", "s1", col_L, sup["csa_popcnt12_lop3"])
    probes_R_code, ops_R, cse_R = emit_folded_row_probes("pR", "s2", col_R_dual, sup["csa_popcnt12_lop3"])

    # Emit zero-NOT mutual-exclusion error accumulators for all 12 pL and 12 pR hits!
    acc_lines: list[str] = []
    # Case 1 (wL=0, wR<=3): eR[b] = mr & s1[b]
    for b in range(12):
        acc_lines.append(f"    uint32_t eL_{b} = ml & s2[{b}];")
        acc_lines.append(f"    uint32_t eR_{b} = mr & s1[{b}];")
    # Case 3 (wL=1 at i, wR<=2): eL[i] |= pL_hit_i; eR[b] |= pL_hit_i & (s1[b] ^ col_L[i]_b)
    for i in range(12):
        acc_lines.append(f"    eL_{i} |= pL_hit_{i};")
        rm = col_L[i]
        for b in range(12):
            imm = "0xF4" if ((rm >> b) & 1) else "0xF8"  # a|(b&~c) vs a|(b&c)
            acc_lines.append(f"    eR_{b} = lop3_imm<{imm}>(eR_{b}, pL_hit_{i}, s1[{b}]);")
    # Case 4 (wR=1 at j, wL<=2): eR[j] |= pR_hit_j; eL[b] |= pR_hit_j & (s2[b] ^ col_R_dual[j]_b)
    for j in range(12):
        acc_lines.append(f"    eR_{j} |= pR_hit_{j};")
        rm = col_R_dual[j]
        for b in range(12):
            imm = "0xF4" if ((rm >> b) & 1) else "0xF8"
            acc_lines.append(f"    eL_{b} = lop3_imm<{imm}>(eL_{b}, pR_hit_{j}, s2[{b}]);")
    # Any-hit reduction via 3-input OR lop3(0xFE) to compute exact wt4_mask = ~any_hit!
    hit_terms = ["mr", "ml"] + [f"pL_hit_{i}" for i in range(12)] + [f"pR_hit_{j}" for j in range(12)]
    cur = list(hit_terms)
    red_idx = 0
    while len(cur) > 1:
        nxt = []
        i = 0
        while i + 2 < len(cur):
            v = f"ah_{red_idx}"
            red_idx += 1
            acc_lines.append(f"    uint32_t {v} = lop3_imm<0xFE>({cur[i]}, {cur[i+1]}, {cur[i+2]});")
            nxt.append(v)
            i += 3
        if i + 1 < len(cur):
            v = f"ah_{red_idx}"
            red_idx += 1
            acc_lines.append(f"    uint32_t {v} = {cur[i]} | {cur[i+1]};")
            nxt.append(v)
        elif i < len(cur):
            nxt.append(cur[i])
        cur = nxt
    acc_lines.append(f"    *wt4_mask_out = ~{cur[0]};")
    for b in range(12):
        acc_lines.append(f"    c_out[{b}] = r[{b}] ^ eL_{b};")
        acc_lines.append(f"    c_out[{b + 12}] = r[{b + 12}] ^ eR_{b};")

    # Also emit `col_L` constant array for GPU K2-B shared-mem LUT syndrome computation
    col_L_arr = ", ".join(f"0x{x:03X}u" for x in col_L)
    syn_rows_arr = ", ".join(f"0x{x:06X}u" for x in g24_syn_masks)

    meta = {
        "bdd_lop3_layer1_cse_hits": cse_L + cse_R,
        "bdd_lop3_probes_total_ops": ops_L + ops_R,
        "col_L": col_L,
        "col_R_dual": col_R_dual,
        "h6_masks": h6_masks,
        "g24_pt_masks": g24_pt_masks,
        "g24_syn_masks": g24_syn_masks,
    }

    cu = f"""// Auto-generated native sm_89 CUDA `lop3.b32` kernels from alien_superopt_results.json
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

template <int IMM8>
__device__ __forceinline__ uint32_t lop3_imm(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return d;
}}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}}

// 128 MiB Cold-L2 GDDR6X flush kernel
extern "C" __global__ void flush_l2_kernel(uint32_t* buf, uint32_t n_words) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (uint32_t i = tid; i < n_words; i += stride) {{
        acc ^= buf[i];
        buf[i] = acc + 1u;
    }}
    if (tid == 0 && acc == 0xDEADBEEFu) buf[0] = acc;
}}

// ============================================================================
// K1: SUPEROPTIMIZED BIT-SLICED `lop3.b32` VS NAIVE XOR2 LINEAR KERNELS
// ============================================================================

{fn_h6_slp}

{fn_h6_naive}

{fn_g24_par_slp}

{fn_g24_par_naive}

{fn_g24_dual_slp}

{fn_g24_syn_slp}

{fn_g24_syn_naive}

{fn_csa_le3}

extern "C" __global__ void k1_h6_par_verify(const uint32_t* in_soa, uint32_t* out_slp, uint32_t* out_naive, uint32_t n_blocks) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t x[6], y1[6], y2[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) x[i] = in_soa[i * n_blocks + tid];
    h6_par_lop3(x, y1);
    h6_par_naive(x, y2);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {{
        out_slp[i * n_blocks + tid] = y1[i];
        out_naive[i * n_blocks + tid] = y2[i];
    }}
}}

extern "C" __global__ void k1_g24_par_verify(const uint32_t* in_soa, uint32_t* out_slp, uint32_t* out_naive, uint32_t n_blocks) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t x[12], y1[12], y2[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) x[i] = in_soa[i * n_blocks + tid];
    g24_par_lop3(x, y1);
    g24_par_naive(x, y2);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {{
        out_slp[i * n_blocks + tid] = y1[i];
        out_naive[i * n_blocks + tid] = y2[i];
    }}
}}

extern "C" __global__ void k1_g24_syn_verify(const uint32_t* in_soa, uint32_t* out_slp, uint32_t* out_naive, uint32_t n_blocks) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t x[24], y1[12], y2[12];
    #pragma unroll
    for (int i = 0; i < 24; ++i) x[i] = in_soa[i * n_blocks + tid];
    g24_syn_lop3(x, y1);
    g24_syn_naive(x, y2);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {{
        out_slp[i * n_blocks + tid] = y1[i];
        out_naive[i * n_blocks + tid] = y2[i];
    }}
}}

// Compute-bound peak kernels (N_ITERS chained iterations per thread, 32 cw/thread -> pure SM LOP3 throughput!)
extern "C" __global__ void k1_h6_peak_lop3(uint32_t* sink, uint32_t n_threads, uint32_t iters) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[6], y[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {{
        h6_par_lop3(x, y);
        #pragma unroll
        for (int i = 0; i < 6; ++i) x[i] = y[(i + 1) % 6] ^ (it + i);
    }}
    sink[tid] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5];
}}

extern "C" __global__ void k1_h6_peak_naive(uint32_t* sink, uint32_t n_threads, uint32_t iters) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[6], y[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {{
        h6_par_naive(x, y);
        #pragma unroll
        for (int i = 0; i < 6; ++i) x[i] = y[(i + 1) % 6] ^ (it + i);
    }}
    sink[tid] = x[0] ^ x[1] ^ x[2] ^ x[3] ^ x[4] ^ x[5];
}}

extern "C" __global__ void k1_g24_par_peak_lop3(uint32_t* sink, uint32_t n_threads, uint32_t iters) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[12], y[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {{
        g24_par_lop3(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) x[i] = y[(i + 1) % 12] ^ (it + i);
    }}
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 12; ++i) acc ^= x[i];
    sink[tid] = acc;
}}

extern "C" __global__ void k1_g24_par_peak_naive(uint32_t* sink, uint32_t n_threads, uint32_t iters) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[12], y[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {{
        g24_par_naive(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) x[i] = y[(i + 1) % 12] ^ (it + i);
    }}
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 12; ++i) acc ^= x[i];
    sink[tid] = acc;
}}

extern "C" __global__ void k1_g24_syn_peak_lop3(uint32_t* sink, uint32_t n_threads, uint32_t iters) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[24], y[12];
    #pragma unroll
    for (int i = 0; i < 24; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {{
        g24_syn_lop3(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) {{
            x[i]      ^= y[i];
            x[i + 12] ^= y[(i + 5) % 12] + it;
        }}
    }}
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc ^= x[i];
    sink[tid] = acc;
}}

extern "C" __global__ void k1_g24_syn_peak_naive(uint32_t* sink, uint32_t n_threads, uint32_t iters) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t x[24], y[12];
    #pragma unroll
    for (int i = 0; i < 24; ++i) x[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x85EBCA6Bu;
    for (uint32_t it = 0; it < iters; ++it) {{
        g24_syn_naive(x, y);
        #pragma unroll
        for (int i = 0; i < 12; ++i) {{
            x[i]      ^= y[i];
            x[i + 12] ^= y[(i + 5) % 12] + it;
        }}
    }}
    uint32_t acc = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc ^= x[i];
    sink[tid] = acc;
}}

// ============================================================================
// K2: GOLAY G24 BOUNDED-DISTANCE DECODERS (ZERO-LUT LOP3 BIT-SLICED VS SMEM LUT!)
// ============================================================================

__device__ __forceinline__ void g24_bdd_lop3_32x(
    const uint32_t r[24], uint32_t c_out[24], uint32_t* wt4_mask_out)
{{
    uint32_t s1[12], s2[12];
    g24_syn_lop3(r, s1);
    g24_dual_lop3(s1, s2);
    uint32_t mr = csa_popcnt12_le3(s1);
    uint32_t ml = csa_popcnt12_le3(s2);
{probes_L_code}
{probes_R_code}
{chr(10).join(acc_lines)}
}}

extern "C" __global__ void k2_bdd_lop3_stream(
    const uint32_t* in_soa, uint32_t* out_soa, uint32_t* wt4_out, uint32_t n_blocks)
{{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blocks) return;
    uint32_t r[24], c[24], w4 = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) r[i] = in_soa[i * n_blocks + tid];
    g24_bdd_lop3_32x(r, c, &w4);
    #pragma unroll
    for (int i = 0; i < 24; ++i) out_soa[i * n_blocks + tid] = c[i];
    wt4_out[tid] = w4;
}}

extern "C" __global__ void k2_bdd_lop3_peak(uint32_t* sink, uint32_t n_threads, uint32_t iters) {{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t r[24], c[24], w4 = 0u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) r[i] = tid * 0x9E3779B9u + (uint32_t)i * 0x27D4EB2Du;
    uint32_t w4_acc = 0u;
    for (uint32_t it = 0; it < iters; ++it) {{
        g24_bdd_lop3_32x(r, c, &w4);
        w4_acc ^= w4;
        #pragma unroll
        for (int i = 0; i < 24; ++i) r[i] = c[(i + 1) % 24] ^ (it + 1u);
    }}
    uint32_t acc = w4_acc;
    #pragma unroll
    for (int i = 0; i < 24; ++i) acc ^= r[i];
    sink[tid] = acc;
}}

// K2-B: 16 KiB Shared-Memory Syndrome-LUT GPU BDD (1 cw/thread, packed uint32_t words)
__constant__ uint32_t C_SYN_ROWS[12] = {{ {syn_rows_arr} }};
__constant__ uint32_t C_COL_L[12] = {{ {col_L_arr} }};

__device__ __forceinline__ uint32_t g24_syn_packed(uint32_t w) {{
    // Fast 12-bit syndrome via hardware __popc (or byte table); 12-bit right half XORs directly!
    uint32_t s = (w >> 12) & 0xFFFu;
    uint32_t lo = w & 0xFFFu;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {{
        if ((lo >> i) & 1u) s ^= C_COL_L[i];
    }}
    return s;
}}

// Even faster branchless 12-bit syndrome via 256-entry + 16-entry shared-mem byte tables (ZERO branches!)
extern "C" __global__ void k2_bdd_smem_lut_stream(
    const uint32_t* __restrict__ in_words,
    uint32_t* __restrict__ out_words,
    const uint32_t* __restrict__ syn_lut_4096,
    const uint16_t* __restrict__ byte0_syn_256,
    const uint16_t* __restrict__ nib1_syn_16,
    uint32_t n_words)
{{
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
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < n_vec4; tid += stride) {{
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
    }}
}}

extern "C" __global__ void k2_bdd_smem_lut_peak(
    uint32_t* __restrict__ sink,
    const uint32_t* __restrict__ syn_lut_4096,
    const uint16_t* __restrict__ byte0_syn_256,
    const uint16_t* __restrict__ nib1_syn_16,
    uint32_t n_threads,
    uint32_t iters)
{{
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
    for (uint32_t it = 0; it < iters; ++it) {{
        uint32_t s = s_b0[w & 0xFFu] ^ s_n1[(w >> 8) & 0xFu] ^ ((w >> 12) & 0xFFFu);
        uint32_t entry = s_lut[s];
        w = ((w ^ (entry & 0xFFFFFFu)) + 0x3579BDu + it) & 0xFFFFFFu;
        acc ^= (entry >> 24) ^ w;
    }}
    sink[tid] = acc;
}}

// ============================================================================
// K3: GPU SUB-BIT & 1-BIT GOLAY FASTSCAN VS RABITQ-1.0B & FP16-DENSE (D=768)
// ============================================================================

// K3-1: FP16-Dense Baseline (1536 B/vec, 384 half2 SoA words -> 100% coalesced!)
extern "C" __global__ void k3_fp16_dense_scan(
    const uint32_t* __restrict__ db_h2_soa,
    const float* __restrict__ q_768,
    float* __restrict__ out_scores,
    uint32_t N)
{{
    __shared__ float sq[768];
    for (uint32_t i = threadIdx.x; i < 768; i += blockDim.x) sq[i] = q_768[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {{
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t p = 0; p < 384; ++p) {{
            uint32_t raw = db_h2_soa[(size_t)p * N + tid];
            float x0 = f16_to_f32((uint16_t)(raw & 0xFFFFu));
            float x1 = f16_to_f32((uint16_t)(raw >> 16));
            acc = fmaf(x0, sq[2 * p], acc);
            acc = fmaf(x1, sq[2 * p + 1], acc);
        }}
        out_scores[tid] = acc;
    }}
}}

// K3-2: RaBitQ-1.0b Baseline (96 B/vec, 24 uint32 SoA words, 12 KiB float[192][16] shared LUT!)
extern "C" __global__ void k3_rabitq1b_scan(
    const uint32_t* __restrict__ db_u32_soa,
    const float* __restrict__ q_nib_lut, // 192 * 16 floats = 12 KiB
    float* __restrict__ out_scores,
    uint32_t N)
{{
    __shared__ float slut[192 * 16];
    for (uint32_t i = threadIdx.x; i < 192 * 16; i += blockDim.x) slut[i] = q_nib_lut[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {{
        float acc = 0.0f;
        #pragma unroll 4
        for (uint32_t w = 0; w < 24; ++w) {{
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
        }}
        out_scores[tid] = acc;
    }}
}}

// K3-3: Golay-[24,8,8] 0.333b (32 B/vec!, 8 uint32 SoA words, DIRECT 16 KiB f16[32][256] block LUT!)
// ZERO runtime bit expansion, ONLY 32 shared-mem lookups per 768D vector!!
extern "C" __global__ void k3_golay_g8_033b_scan(
    const uint32_t* __restrict__ db_u32_soa,
    const uint16_t* __restrict__ q_g8_lut_h16, // 32 * 256 f16 = 16 KiB!
    float* __restrict__ out_scores,
    uint32_t N)
{{
    __shared__ uint16_t slut[32 * 256];
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(q_g8_lut_h16);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(slut);
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) dst32[i] = src32[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {{
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8; ++w) {{
            uint32_t v = db_u32_soa[(size_t)w * N + tid];
            uint32_t b = w * 1024u; // 4 blocks * 256
            acc += f16_to_f32(slut[b +   0u + ( v        & 0xFFu)]);
            acc += f16_to_f32(slut[b + 256u + ((v >>  8) & 0xFFu)]);
            acc += f16_to_f32(slut[b + 512u + ((v >> 16) & 0xFFu)]);
            acc += f16_to_f32(slut[b + 768u + ((v >> 24) & 0xFFu)]);
        }}
        out_scores[tid] = acc;
    }}
}}

// K3-4: Golay-G24 0.500b (48 B/vec, 12 uint32 SoA words = 32 x 12-bit indices, 8 KiB G24 parity + 12 KiB nibble LUT!)
extern "C" __global__ void k3_golay_g24_050b_scan(
    const uint32_t* __restrict__ db_u32_soa, // 12 uint32 per vec: every 3 uint32 = 8 x 12-bit Golay indices!
    const uint16_t* __restrict__ g24_par_4096, // 8 KiB
    const float* __restrict__ q_nib_lut,       // 12 KiB (192 * 16)
    float* __restrict__ out_scores,
    uint32_t N)
{{
    __shared__ uint16_t spar[4096];
    __shared__ float slut[192 * 16];
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) spar[i] = g24_par_4096[i];
    for (uint32_t i = threadIdx.x; i < 192 * 16; i += blockDim.x) slut[i] = q_nib_lut[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {{
        float acc = 0.0f;
        // 4 groups of 3 uint32 (= 96 bits = 8 x 12-bit Golay blocks = 192D per group!)
        #pragma unroll
        for (uint32_t g = 0; g < 4; ++g) {{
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
            for (uint32_t k = 0; k < 8; ++k) {{
                uint32_t m = ms[k];
                uint32_t p = spar[m];
                uint32_t b = (g * 8u + k) * 96u; // 6 nibbles * 16 entries
                acc += slut[b +  0u + ( m       & 0xFu)];
                acc += slut[b + 16u + ((m >> 4) & 0xFu)];
                acc += slut[b + 32u + ((m >> 8) & 0xFu)];
                acc += slut[b + 48u + ( p       & 0xFu)];
                acc += slut[b + 64u + ((p >> 4) & 0xFu)];
                acc += slut[b + 80u + ((p >> 8) & 0xFu)];
            }}
        }}
        out_scores[tid] = acc;
    }}
}}

// K3-5: 2xGolay 1.000b (96 B/vec = 2 x 48B G24 sharing the EXACT SAME 20 KiB shared mem!)
extern "C" __global__ void k3_golay_2xgolay_100b_scan(
    const uint32_t* __restrict__ db_m1_soa,
    const uint32_t* __restrict__ db_m2_soa,
    const uint16_t* __restrict__ g24_par_4096,
    const float* __restrict__ q_nib_lut,
    float* __restrict__ out_scores,
    uint32_t N)
{{
    __shared__ uint16_t spar[4096];
    __shared__ float slut[192 * 16];
    for (uint32_t i = threadIdx.x; i < 4096; i += blockDim.x) spar[i] = g24_par_4096[i];
    for (uint32_t i = threadIdx.x; i < 192 * 16; i += blockDim.x) slut[i] = q_nib_lut[i];
    __syncthreads();

    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < N; tid += stride) {{
        float a1 = 0.0f, a2 = 0.0f;
        #pragma unroll
        for (uint32_t g = 0; g < 4; ++g) {{
            uint32_t u0 = db_m1_soa[(size_t)(3 * g + 0) * N + tid];
            uint32_t u1 = db_m1_soa[(size_t)(3 * g + 1) * N + tid];
            uint32_t u2 = db_m1_soa[(size_t)(3 * g + 2) * N + tid];
            uint32_t v0 = db_m2_soa[(size_t)(3 * g + 0) * N + tid];
            uint32_t v1 = db_m2_soa[(size_t)(3 * g + 1) * N + tid];
            uint32_t v2 = db_m2_soa[(size_t)(3 * g + 2) * N + tid];
            uint32_t m1s[8] = {{
                u0 & 0xFFFu, (u0 >> 12) & 0xFFFu, ((u0 >> 24) | ((u1 & 0xFu) << 8)) & 0xFFFu,
                (u1 >> 4) & 0xFFFu, (u1 >> 16) & 0xFFFu, ((u1 >> 28) | ((u2 & 0xFFu) << 4)) & 0xFFFu,
                (u2 >> 8) & 0xFFFu, (u2 >> 20) & 0xFFFu
            }};
            uint32_t m2s[8] = {{
                v0 & 0xFFFu, (v0 >> 12) & 0xFFFu, ((v0 >> 24) | ((v1 & 0xFu) << 8)) & 0xFFFu,
                (v1 >> 4) & 0xFFFu, (v1 >> 16) & 0xFFFu, ((v1 >> 28) | ((v2 & 0xFFu) << 4)) & 0xFFFu,
                (v2 >> 8) & 0xFFFu, (v2 >> 20) & 0xFFFu
            }};
            #pragma unroll
            for (uint32_t k = 0; k < 8; ++k) {{
                uint32_t m1 = m1s[k], p1 = spar[m1];
                uint32_t m2 = m2s[k], p2 = spar[m2];
                uint32_t b = (g * 8u + k) * 96u;
                a1 += slut[b +  0u + ( m1       & 0xFu)] + slut[b + 16u + ((m1 >> 4) & 0xFu)]
                    + slut[b + 32u + ((m1 >> 8) & 0xFu)] + slut[b + 48u + ( p1       & 0xFu)]
                    + slut[b + 64u + ((p1 >> 4) & 0xFu)] + slut[b + 80u + ((p1 >> 8) & 0xFu)];
                a2 += slut[b +  0u + ( m2       & 0xFu)] + slut[b + 16u + ((m2 >> 4) & 0xFu)]
                    + slut[b + 32u + ((m2 >> 8) & 0xFu)] + slut[b + 48u + ( p2       & 0xFu)]
                    + slut[b + 64u + ((p2 >> 4) & 0xFu)] + slut[b + 80u + ((p2 >> 8) & 0xFu)];
            }}
        }}
        out_scores[tid] = 1.5f * a1 + a2;
    }}
}}
"""
    return cu, meta


# ============================================================================
# 3. CPU REFERENCE BUILDERS & EXHAUSTIVE PARITY + BENCHMARK RUNNER
# ============================================================================

def build_sys_g24_tables(col_L: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 4096-entry G24 parity table, 4096-entry BDD syndrome LUT, and byte0/nib1 syndrome tables."""
    # Systematic codeword for 12-bit message m: low 12 bits = m, high 12 bits = parity(m) = XOR_{i: m_i=1} col_L[i]
    # Check: syndrome of (m | (par << 12)) = XOR_{i: m_i=1} col_L[i] ^ par == 0!
    g24_par = np.zeros(4096, dtype=np.uint16)
    for m in range(4096):
        p = 0
        for i in range(12):
            if (m >> i) & 1:
                p ^= col_L[i]
        g24_par[m] = p

    byte0_syn = np.zeros(256, dtype=np.uint16)
    for b in range(256):
        s = 0
        for i in range(8):
            if (b >> i) & 1:
                s ^= col_L[i]
        byte0_syn[b] = s

    nib1_syn = np.zeros(16, dtype=np.uint16)
    for n in range(16):
        s = 0
        for i in range(4):
            if (n >> i) & 1:
                s ^= col_L[8 + i]
        nib1_syn[n] = s

    # Exhaustive 4096-entry BDD syndrome LUT: entry = (wt4_flag << 24) | err_24b
    syn_lut = np.full(4096, 1 << 24, dtype=np.uint32)  # default wt4_flag=1, err=0
    # Weight 0
    syn_lut[0] = 0
    # Weight 1..3
    unit_syn = [col_L[i] for i in range(12)] + [1 << j for j in range(12)]
    for i in range(24):
        syn_lut[unit_syn[i]] = 1 << i
    for i in range(24):
        for j in range(i + 1, 24):
            syn_lut[unit_syn[i] ^ unit_syn[j]] = (1 << i) | (1 << j)
    for i in range(24):
        for j in range(i + 1, 24):
            for k in range(j + 1, 24):
                syn_lut[unit_syn[i] ^ unit_syn[j] ^ unit_syn[k]] = (1 << i) | (1 << j) | (1 << k)
    assert int(np.sum((syn_lut >> 24) == 0)) == 2325
    assert int(np.sum((syn_lut >> 24) == 1)) == 1771
    return g24_par, syn_lut, byte0_syn, nib1_syn


def main() -> None:
    sup = json.loads(SUPEROPT_JSON.read_text(encoding="utf-8"))
    cfg = json.loads(GFNI_CFG_JSON.read_text(encoding="utf-8"))

    cu_src, meta = build_cuda_source(sup, cfg)
    CU_OUT.write_text(cu_src, encoding="utf-8")

    drv = NvrtcCudaDriver(cu_src)
    print(f"Compiled {CU_OUT.name} for {drv.device_name} (sm_89): {drv.cubin_bytes} B CUBIN in {drv.compile_ms:.1f} ms")
    print(f"Zero-NOT BDD L1 CSE hits: {meta['bdd_lop3_layer1_cse_hits']}, probe lop3 ops: {meta['bdd_lop3_probes_total_ops']}")

    col_L = meta["col_L"]
    g24_par, syn_lut, byte0_syn, nib1_syn = build_sys_g24_tables(col_L)

    # Allocate 128 MiB Cold-L2 flush buffer & lock GPU strictly into P0 boost clocks!
    flush_fn = drv.get_func("flush_l2_kernel")
    flush_words = 32 * 1024 * 1024  # 128 MiB
    d_flush = drv.alloc_empty(flush_words * 4)
    flush_args = [d_flush, ctypes.c_uint32(flush_words)]
    flush_grid = 1024
    for _ in range(40):
        drv.launch(flush_fn, flush_grid, 256, flush_args)

    rng = np.random.default_rng(20260409)

    # ========================================================================
    # K1: VERIFY 100% BIT-EXACT PARITY + BENCHMARK PEAK SM THROUGHPUT
    # ========================================================================
    print("\n=== K1: SUPEROPTIMIZED `lop3.b32` VS NAIVE XOR2 (32 cw/thread) ===")
    n_ver = 4096  # 131,072 codewords!
    x24_host = rng.integers(0, 1 << 32, size=(24, n_ver), dtype=np.uint32)
    d_x24 = drv.alloc_htod(x24_host)
    d_o1 = drv.alloc_empty(12 * n_ver * 4)
    d_o2 = drv.alloc_empty(12 * n_ver * 4)
    o1 = np.empty((12, n_ver), dtype=np.uint32)
    o2 = np.empty((12, n_ver), dtype=np.uint32)

    for kname, rows in [("k1_h6_par_verify", 6), ("k1_g24_par_verify", 12), ("k1_g24_syn_verify", 12)]:
        fn = drv.get_func(kname)
        drv.launch(fn, (n_ver + 255) // 256, 256, [d_x24, d_o1, d_o2, ctypes.c_uint32(n_ver)])
        drv.dtoh(d_o1, o1)
        drv.dtoh(d_o2, o2)
        assert np.array_equal(o1[:rows], o2[:rows]), f"K1 mismatch in {kname}!"
    print("  K1 Parity: H6_parity, G24_parity, G24_syndrome 100% bit-exact over 131,072 codewords each!")
    drv.free(d_x24); drv.free(d_o1); drv.free(d_o2)

    # Peak SM compute benchmark: 65,536 threads * 2048 iters * 32 cw = 4.295 billion codewords!
    n_peak_th = 65536
    iters_k1 = 2048
    total_cw_k1 = n_peak_th * iters_k1 * 32
    d_sink = drv.alloc_empty(n_peak_th * 4)

    k1_res: dict[str, dict] = {}
    for label, fn_l, fn_n, ops_l, ops_n in [
        ("H6_parity", "k1_h6_peak_lop3", "k1_h6_peak_naive", 6, 18),
        ("G24_parity_PT", "k1_g24_par_peak_lop3", "k1_g24_par_peak_naive", 21, 72),
        ("G24_syndrome", "k1_g24_syn_peak_lop3", "k1_g24_syn_peak_naive", 28, 84),
    ]:
        ms_l = drv.time_kernel_ms(
            drv.get_func(fn_l), n_peak_th // 256, 256,
            [d_sink, ctypes.c_uint32(n_peak_th), ctypes.c_uint32(iters_k1)],
        )
        ms_n = drv.time_kernel_ms(
            drv.get_func(fn_n), n_peak_th // 256, 256,
            [d_sink, ctypes.c_uint32(n_peak_th), ctypes.c_uint32(iters_k1)],
        )
        tcws_l = (total_cw_k1 / (ms_l * 1e-3)) / 1e12
        tcws_n = (total_cw_k1 / (ms_n * 1e-3)) / 1e12
        sp = ms_n / ms_l
        k1_res[label] = {
            "lop3_ops": ops_l, "naive_xor2_ops": ops_n,
            "lop3_ms": round(ms_l, 4), "naive_ms": round(ms_n, 4),
            "lop3_tcw_s": round(tcws_l, 3), "naive_tcw_s": round(tcws_n, 3),
            "speedup": round(sp, 3),
        }
        print(f"  {label:14s}: lop3={ms_l:6.3f} ms ({tcws_l:6.3f} Tcw/s) vs naive={ms_n:6.3f} ms ({tcws_n:6.3f} Tcw/s) -> {sp:.2f}x!")

    # ========================================================================
    # K2: EXHAUSTIVE ALL-4,096-SYNDROME PARITY + PEAK & COLD-L2 STREAM BDD BENCH
    # ========================================================================
    print("\n=== K2: GOLAY G24 BDD — ZERO-LUT `lop3.b32` (32 cw/th) VS 16 KiB SMEM LUT ===")
    # Construct ALL 4,096 distinct syndromes paired with random valid G24 codewords (128 blocks of 32 words!)
    n_syn_blocks = 128  # 128 * 32 = 4,096 words covering EVERY syndrome 0..4095!
    rand_msgs = rng.integers(0, 4096, size=4096, dtype=np.uint32)
    true_cws = rand_msgs | (g24_par[rand_msgs].astype(np.uint32) << 12)
    # Inject exact error patterns whose syndrome equals `s` (for wt<=3, use exact error; for wt=4, use `s << 12`!)
    err_inj = np.zeros(4096, dtype=np.uint32)
    exp_wt4 = np.zeros(4096, dtype=np.uint32)
    exp_out = np.zeros(4096, dtype=np.uint32)
    for s in range(4096):
        ent = int(syn_lut[s])
        if (ent >> 24) == 0:
            err_inj[s] = ent & 0xFFFFFF
            exp_wt4[s] = 0
            exp_out[s] = int(true_cws[s])
        else:
            # Pure right-half error pattern `s << 12` has exact syndrome `s` (wt=4 coset)!
            err_inj[s] = s << 12
            exp_wt4[s] = 1
            exp_out[s] = int(true_cws[s] ^ (s << 12))
    rx_words = true_cws ^ err_inj

    # Transpose rx_words (4096,) -> bit-sliced (24, 128) uint32
    rx_bs = np.zeros((24, n_syn_blocks), dtype=np.uint32)
    for blk in range(n_syn_blocks):
        w32 = rx_words[blk * 32 : (blk + 1) * 32]
        for bit in range(24):
            bits = ((w32 >> bit) & 1).astype(np.uint32)
            val = 0
            for lane in range(32):
                val |= int(bits[lane]) << lane
            rx_bs[bit, blk] = val

    d_syn_lut = drv.alloc_htod(syn_lut)
    d_b0_syn = drv.alloc_htod(byte0_syn)
    d_n1_syn = drv.alloc_htod(nib1_syn)

    # Run K2-A (Zero-LUT lop3 bit-sliced) on ALL 4,096 syndromes
    d_rx_bs = drv.alloc_htod(rx_bs)
    d_out_bs = drv.alloc_empty(rx_bs.nbytes)
    d_wt4_bs = drv.alloc_empty(n_syn_blocks * 4)
    drv.launch(
        drv.get_func("k2_bdd_lop3_stream"),
        1, 128, [d_rx_bs, d_out_bs, d_wt4_bs, ctypes.c_uint32(n_syn_blocks)],
    )
    out_bs = np.empty_like(rx_bs)
    wt4_bs = np.empty(n_syn_blocks, dtype=np.uint32)
    drv.dtoh(d_out_bs, out_bs)
    drv.dtoh(d_wt4_bs, wt4_bs)

    # Unpack bit-sliced output & verify EVERY SINGLE ONE of the 4,096 syndromes!
    mismatches_k2a = 0
    for s in range(4096):
        blk, lane = s >> 5, s & 31
        cw = 0
        for bit in range(24):
            cw |= ((int(out_bs[bit, blk]) >> lane) & 1) << bit
        w4 = (int(wt4_bs[blk]) >> lane) & 1
        if w4 != int(exp_wt4[s]) or cw != int(exp_out[s]):
            mismatches_k2a += 1
    assert mismatches_k2a == 0, f"K2-A Zero-LUT lop3 BDD failed on {mismatches_k2a}/4096 syndromes!"

    # Run K2-B (16 KiB Shared-Mem LUT) on ALL 4,096 syndromes
    d_rx_w = drv.alloc_htod(rx_words)
    d_out_w = drv.alloc_empty(rx_words.nbytes)
    drv.launch(
        drv.get_func("k2_bdd_smem_lut_stream"),
        4096 // 256, 256,
        [d_rx_w, d_out_w, d_syn_lut, d_b0_syn, d_n1_syn, ctypes.c_uint32(4096)],
    )
    out_w = np.empty_like(rx_words)
    drv.dtoh(d_out_w, out_w)
    mismatches_k2b = int(np.sum((out_w & 0xFFFFFF) != exp_out) + np.sum((out_w >> 24) != exp_wt4))
    assert mismatches_k2b == 0, f"K2-B SMEM LUT BDD failed on {mismatches_k2b}/4096 syndromes!"
    print("  K2 Parity: BOTH Zero-LUT lop3 BDD & 16 KiB SMEM-LUT BDD verified 0/4096 mismatches (2325 wt<=3 + 1771 wt=4)!")
    drv.free(d_rx_bs); drv.free(d_out_bs); drv.free(d_wt4_bs); drv.free(d_rx_w); drv.free(d_out_w)

    # K2 Peak Compute Benchmark (pure SM throughput)
    iters_k2a = 128  # 65536 * 128 * 32 = 268.4M codewords
    ms_k2a_peak = drv.time_kernel_ms(
        drv.get_func("k2_bdd_lop3_peak"), n_peak_th // 256, 256,
        [d_sink, ctypes.c_uint32(n_peak_th), ctypes.c_uint32(iters_k2a)],
    )
    gcws_k2a_peak = (n_peak_th * iters_k2a * 32 / (ms_k2a_peak * 1e-3)) / 1e9

    iters_k2b = 4096  # 65536 * 4096 * 1 = 268.4M codewords (exact same total work!)
    ms_k2b_peak = drv.time_kernel_ms(
        drv.get_func("k2_bdd_smem_lut_peak"), n_peak_th // 256, 256,
        [d_sink, d_syn_lut, d_b0_syn, d_n1_syn, ctypes.c_uint32(n_peak_th), ctypes.c_uint32(iters_k2b)],
    )
    gcws_k2b_peak = (n_peak_th * iters_k2b / (ms_k2b_peak * 1e-3)) / 1e9

    # K2 Cold-L2 GDDR6X Streaming Benchmark (33,554,432 codewords! 96 MiB in + 96 MiB out = 192 MiB!)
    n_stream_cw = 33_554_432
    n_stream_bs = n_stream_cw // 32  # 1,048,576 blocks * 24 u32 = 100.7 MiB!
    d_bs_in = drv.alloc_empty(24 * n_stream_bs * 4)
    d_bs_out = drv.alloc_empty(24 * n_stream_bs * 4)
    d_bs_w4 = drv.alloc_empty(n_stream_bs * 4)
    ms_k2a_cold = drv.time_kernel_ms(
        drv.get_func("k2_bdd_lop3_stream"), n_stream_bs // 256, 256,
        [d_bs_in, d_bs_out, d_bs_w4, ctypes.c_uint32(n_stream_bs)],
        flush_fn=flush_fn, flush_args=flush_args, flush_grid=flush_grid,
    )
    gcws_k2a_cold = (n_stream_cw / (ms_k2a_cold * 1e-3)) / 1e9
    gbs_k2a_cold = ((24 * n_stream_bs * 4 * 2 + n_stream_bs * 4) / (ms_k2a_cold * 1e-3)) / 1e9
    drv.free(d_bs_in); drv.free(d_bs_out); drv.free(d_bs_w4)

    # K2-B Cold-L2 Streaming (33,554,432 packed u32, uint4-vectorized, steel-manned best grid!)
    d_w_in = drv.alloc_empty(n_stream_cw * 4)
    d_w_out = drv.alloc_empty(n_stream_cw * 4)
    k2b_fn = drv.get_func("k2_bdd_smem_lut_stream")
    k2b_args = [d_w_in, d_w_out, d_syn_lut, d_b0_syn, d_n1_syn, ctypes.c_uint32(n_stream_cw)]
    ms_k2b_cold = min(
        drv.time_kernel_ms(
            k2b_fn, gx, 256, k2b_args,
            flush_fn=flush_fn, flush_args=flush_args, flush_grid=flush_grid,
        )
        for gx in (528, 1056, 2112, 4096)
    )
    gcws_k2b_cold = (n_stream_cw / (ms_k2b_cold * 1e-3)) / 1e9
    gbs_k2b_cold = ((n_stream_cw * 4 * 2) / (ms_k2b_cold * 1e-3)) / 1e9
    drv.free(d_w_in); drv.free(d_w_out); drv.free(d_sink)
    drv.free(d_syn_lut); drv.free(d_b0_syn); drv.free(d_n1_syn)

    print(f"  K2-A Zero-LUT lop3 BDD  : Peak = {gcws_k2a_peak:6.2f} Gcw/s | Cold-L2 = {gcws_k2a_cold:6.2f} Gcw/s ({gbs_k2a_cold:5.1f} GB/s)")
    print(f"  K2-B 16KiB SMEM-LUT BDD : Peak = {gcws_k2b_peak:6.2f} Gcw/s | Cold-L2 = {gcws_k2b_cold:6.2f} Gcw/s ({gbs_k2b_cold:5.1f} GB/s)")

    # ========================================================================
    # K3: GPU SUB-BIT & 1-BIT GOLAY FASTSCAN VS RABITQ-1.0B & FP16-DENSE (N=1M, D=768)
    # ========================================================================
    print("\n=== K3: GPU FASTSCAN (N = 1,048,576, D = 768, Cold-L2 128 MiB Flush) ===")
    N_VEC = 1_048_576
    D_DIM = 768
    q_vec = rng.standard_normal(D_DIM).astype(np.float32)
    q_vec /= np.linalg.norm(q_vec)

    # Build nibble query LUT: 192 x 16 float32 (12 KiB)
    q_nib_lut = np.zeros((192, 16), dtype=np.float32)
    for b in range(192):
        qb = q_vec[4 * b : 4 * b + 4]
        for idx in range(16):
            s0 = -qb[0] if (idx & 1) else qb[0]
            s1 = -qb[1] if (idx & 2) else qb[1]
            s2 = -qb[2] if (idx & 4) else qb[2]
            s3 = -qb[3] if (idx & 8) else qb[3]
            q_nib_lut[b, idx] = s0 + s1 + s2 + s3

    # Build direct [24, 8, 8] 24D block query LUT: 32 x 256 float16 (16 KiB!)
    G8_sys = np.array(sup["subcodes"]["G8_sys"], dtype=np.uint8)  # (8, 24)
    g8_pm = np.zeros((256, 24), dtype=np.float32)
    for m in range(256):
        bits = np.zeros(24, dtype=np.uint8)
        for i in range(8):
            if (m >> i) & 1:
                bits ^= G8_sys[i]
        g8_pm[m] = np.where(bits == 1, -1.0, 1.0)
    q_g8_lut_f32 = np.zeros((32, 256), dtype=np.float32)
    for b in range(32):
        q_g8_lut_f32[b] = g8_pm @ q_vec[24 * b : 24 * b + 24]
    q_g8_lut_h16 = q_g8_lut_f32.astype(np.float16)

    # Step K3-A: Exact parity check on N_PAR = 4,096 vectors for ALL 5 kernels!
    N_PAR = 4096
    d_q768 = drv.alloc_htod(q_vec)
    d_qnib = drv.alloc_htod(q_nib_lut)
    d_qg8 = drv.alloc_htod(q_g8_lut_h16)
    d_g24_par = drv.alloc_htod(g24_par)
    d_out_par = drv.alloc_empty(N_PAR * 4)
    out_par = np.empty(N_PAR, dtype=np.float32)

    # 1) FP16 parity
    x_f16 = rng.standard_normal((N_PAR, D_DIM)).astype(np.float16)
    x_h2_soa = np.ascontiguousarray(x_f16.view(np.uint32).T)  # (384, N_PAR)
    d_tmp = drv.alloc_htod(x_h2_soa)
    drv.launch(drv.get_func("k3_fp16_dense_scan"), N_PAR // 256, 256, [d_tmp, d_q768, d_out_par, ctypes.c_uint32(N_PAR)])
    drv.dtoh(d_out_par, out_par)
    ref_fp16 = x_f16.astype(np.float32) @ q_vec
    err_fp16 = float(np.max(np.abs(out_par - ref_fp16)))
    assert err_fp16 < 1e-4, f"FP16 parity fail: {err_fp16}"
    drv.free(d_tmp)

    # 2) RaBitQ-1.0b parity
    rab_u32 = rng.integers(0, 1 << 32, size=(24, N_PAR), dtype=np.uint32)
    d_tmp = drv.alloc_htod(rab_u32)
    drv.launch(drv.get_func("k3_rabitq1b_scan"), N_PAR // 256, 256, [d_tmp, d_qnib, d_out_par, ctypes.c_uint32(N_PAR)])
    drv.dtoh(d_out_par, out_par)
    # CPU reference
    ref_rab = np.zeros(N_PAR, dtype=np.float32)
    for w in range(24):
        v = rab_u32[w]
        for k in range(8):
            ref_rab += q_nib_lut[w * 8 + k, (v >> (4 * k)) & 0xF]
    err_rab = float(np.max(np.abs(out_par - ref_rab)))
    assert err_rab < 1e-4, f"RaBitQ parity fail: {err_rab}"
    drv.free(d_tmp)

    # 3) Golay-[24,8,8] 0.333b parity
    g8_codes = rng.integers(0, 256, size=(32, N_PAR), dtype=np.uint8)
    g8_u32 = np.zeros((8, N_PAR), dtype=np.uint32)
    for w in range(8):
        g8_u32[w] = (
            g8_codes[4 * w].astype(np.uint32)
            | (g8_codes[4 * w + 1].astype(np.uint32) << 8)
            | (g8_codes[4 * w + 2].astype(np.uint32) << 16)
            | (g8_codes[4 * w + 3].astype(np.uint32) << 24)
        )
    d_tmp = drv.alloc_htod(g8_u32)
    drv.launch(drv.get_func("k3_golay_g8_033b_scan"), N_PAR // 256, 256, [d_tmp, d_qg8, d_out_par, ctypes.c_uint32(N_PAR)])
    drv.dtoh(d_out_par, out_par)
    ref_g8 = np.zeros(N_PAR, dtype=np.float32)
    for b in range(32):
        ref_g8 += q_g8_lut_f32[b, g8_codes[b]]
    err_g8 = float(np.max(np.abs(out_par - ref_g8)))
    assert err_g8 < 2e-2, f"Golay-G8 parity fail: {err_g8}"
    drv.free(d_tmp)

    # 4) Golay-G24 0.500b & 5) 2xGolay 1.000b parity
    def pack_g24_soa(m_arr: np.ndarray) -> np.ndarray:
        # m_arr: (32, N) uint32 in [0..4095] -> (12, N) uint32 (4 groups of 8x12b -> 3x32b)
        n = m_arr.shape[1]
        out = np.zeros((12, n), dtype=np.uint32)
        for g in range(4):
            m = [m_arr[8 * g + k] for k in range(8)]
            out[3 * g + 0] = m[0] | (m[1] << 12) | ((m[2] & 0xFF) << 24)
            out[3 * g + 1] = (m[2] >> 8) | (m[3] << 4) | (m[4] << 16) | ((m[5] & 0xF) << 28)
            out[3 * g + 2] = (m[5] >> 4) | (m[6] << 8) | (m[7] << 20)
        return out

    def cpu_g24_score(m_arr: np.ndarray) -> np.ndarray:
        s = np.zeros(m_arr.shape[1], dtype=np.float32)
        for blk in range(32):
            m = m_arr[blk]
            p = g24_par[m].astype(np.uint32)
            s += q_nib_lut[6 * blk + 0, m & 0xF] + q_nib_lut[6 * blk + 1, (m >> 4) & 0xF] + q_nib_lut[6 * blk + 2, (m >> 8) & 0xF]
            s += q_nib_lut[6 * blk + 3, p & 0xF] + q_nib_lut[6 * blk + 4, (p >> 4) & 0xF] + q_nib_lut[6 * blk + 5, (p >> 8) & 0xF]
        return s

    m1_par = rng.integers(0, 4096, size=(32, N_PAR), dtype=np.uint32)
    m2_par = rng.integers(0, 4096, size=(32, N_PAR), dtype=np.uint32)
    d_m1p = drv.alloc_htod(pack_g24_soa(m1_par))
    d_m2p = drv.alloc_htod(pack_g24_soa(m2_par))
    drv.launch(drv.get_func("k3_golay_g24_050b_scan"), N_PAR // 256, 256, [d_m1p, d_g24_par, d_qnib, d_out_par, ctypes.c_uint32(N_PAR)])
    drv.dtoh(d_out_par, out_par)
    ref_g24_1 = cpu_g24_score(m1_par)
    err_g24 = float(np.max(np.abs(out_par - ref_g24_1)))
    assert err_g24 < 1e-4, f"Golay-G24 parity fail: {err_g24}"

    drv.launch(drv.get_func("k3_golay_2xgolay_100b_scan"), N_PAR // 256, 256, [d_m1p, d_m2p, d_g24_par, d_qnib, d_out_par, ctypes.c_uint32(N_PAR)])
    drv.dtoh(d_out_par, out_par)
    ref_2g = 1.5 * ref_g24_1 + cpu_g24_score(m2_par)
    err_2g = float(np.max(np.abs(out_par - ref_2g)))
    assert err_2g < 1e-4, f"2xGolay parity fail: {err_2g}"
    drv.free(d_m1p); drv.free(d_m2p); drv.free(d_out_par)
    print(f"  K3 Parity: ALL 5 GPU scan kernels PASS (max err: fp16={err_fp16:.1e}, rab={err_rab:.1e}, g8={err_g8:.1e}, g24={err_g24:.1e}, 2g={err_2g:.1e})")

    # Step K3-B: Cold-L2 GDDR6X Benchmarking at N = 1,048,576 vectors (D = 768) — symmetric best-grid per kernel!
    d_out_1m = drv.alloc_empty(N_VEC * 4)
    k3_res: dict[str, dict] = {}

    def bench_k3(name: str, bpv: int, fn_name: str, alloc_bytes_list: list[int], make_args):
        d_bufs = [drv.alloc_empty(nb) for nb in alloc_bytes_list]
        args = make_args(d_bufs)
        fn = drv.get_func(fn_name)
        best_cold_ms, best_gx = 1e9, 4096
        for gx in (528, 1024, 2048, 4096):
            ms = drv.time_kernel_ms(
                fn, gx, 256, args,
                flush_fn=flush_fn, flush_args=flush_args, flush_grid=flush_grid,
            )
            if ms < best_cold_ms:
                best_cold_ms, best_gx = ms, gx
        ms_cold = best_cold_ms
        ms_warm = drv.time_kernel_ms(fn, best_gx, 256, args)
        for db in d_bufs:
            drv.free(db)
        total_bytes = N_VEC * (bpv + 4)
        bvecs_cold = (N_VEC / (ms_cold * 1e-3)) / 1e9
        bvecs_warm = (N_VEC / (ms_warm * 1e-3)) / 1e9
        gbs_cold = (total_bytes / (ms_cold * 1e-3)) / 1e9
        k3_res[name] = {
            "bytes_per_vec": bpv,
            "db_mib": round(N_VEC * bpv / (1024 * 1024), 2),
            "cold_l2_ms": round(ms_cold, 4),
            "warm_l2_ms": round(ms_warm, 4),
            "cold_l2_bvecs_s": round(bvecs_cold, 3),
            "warm_l2_bvecs_s": round(bvecs_warm, 3),
            "cold_l2_gbs": round(gbs_cold, 1),
        }
        print(
            f"  {name:24s} | {bpv:4d} B/v ({N_VEC*bpv/(1024*1024):6.1f} MiB) | "
            f"Cold={ms_cold:6.3f} ms ({bvecs_cold:5.2f} Bv/s, {gbs_cold:5.1f} GB/s) | Warm={ms_warm:6.3f} ms ({bvecs_warm:5.2f} Bv/s)"
        )

    bench_k3("FP16-Dense", 1536, "k3_fp16_dense_scan", [N_VEC * 1536],
             lambda b: [b[0], d_q768, d_out_1m, ctypes.c_uint32(N_VEC)])
    bench_k3("RaBitQ-1.0b", 96, "k3_rabitq1b_scan", [N_VEC * 96],
             lambda b: [b[0], d_qnib, d_out_1m, ctypes.c_uint32(N_VEC)])
    bench_k3("Golay-[24,8,8] 0.333b", 32, "k3_golay_g8_033b_scan", [N_VEC * 32],
             lambda b: [b[0], d_qg8, d_out_1m, ctypes.c_uint32(N_VEC)])
    bench_k3("Golay-G24 0.500b", 48, "k3_golay_g24_050b_scan", [N_VEC * 48],
             lambda b: [b[0], d_g24_par, d_qnib, d_out_1m, ctypes.c_uint32(N_VEC)])
    bench_k3("2xGolay 1.000b", 96, "k3_golay_2xgolay_100b_scan", [N_VEC * 48, N_VEC * 48],
             lambda b: [b[0], b[1], d_g24_par, d_qnib, d_out_1m, ctypes.c_uint32(N_VEC)])

    drv.free(d_q768); drv.free(d_qnib); drv.free(d_qg8); drv.free(d_g24_par); drv.free(d_out_1m); drv.free(d_flush)

    fp16_ms = k3_res["FP16-Dense"]["cold_l2_ms"]
    rab_ms = k3_res["RaBitQ-1.0b"]["cold_l2_ms"]
    for d in k3_res.values():
        d["speedup_vs_fp16"] = round(fp16_ms / d["cold_l2_ms"], 2)
        d["speedup_vs_rabitq1b"] = round(rab_ms / d["cold_l2_ms"], 2)

    out = {
        "device": drv.device_name,
        "arch": "sm_89",
        "cubin_bytes": drv.cubin_bytes,
        "nvrtc_compile_ms": round(drv.compile_ms, 2),
        "k1_slp_lop3_vs_naive": k1_res,
        "k2_bdd": {
            "all_4096_syndromes_mismatches_lop3": mismatches_k2a,
            "all_4096_syndromes_mismatches_smem_lut": mismatches_k2b,
            "lop3_layer1_cse_hits": meta["bdd_lop3_layer1_cse_hits"],
            "lop3_probes_total_ops": meta["bdd_lop3_probes_total_ops"],
            "zero_lut_lop3_peak_gcw_s": round(gcws_k2a_peak, 3),
            "zero_lut_lop3_cold_gcw_s": round(gcws_k2a_cold, 3),
            "zero_lut_lop3_cold_gbs": round(gbs_k2a_cold, 1),
            "smem_lut_peak_gcw_s": round(gcws_k2b_peak, 3),
            "smem_lut_cold_gcw_s": round(gcws_k2b_cold, 3),
            "smem_lut_cold_gbs": round(gbs_k2b_cold, 1),
        },
        "k3_fastscan_1m_d768": k3_res,
        "k3_parity_max_err": {
            "fp16": err_fp16, "rabitq1b": err_rab, "golay_g8": err_g8,
            "golay_g24": err_g24, "golay_2xgolay": err_2g,
        },
    }
    JSON_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {JSON_OUT}")


if __name__ == "__main__":
    main()
