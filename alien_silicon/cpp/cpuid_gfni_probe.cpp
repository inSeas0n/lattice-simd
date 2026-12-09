#include <immintrin.h>
#include <intrin.h>
#include <cstdio>
#include <cstdint>

int main() {
    int info7[4] = {0};
    __cpuidex(info7, 7, 0);
    bool avx512f      = (info7[1] >> 16) & 1;
    bool avx512bw     = (info7[1] >> 30) & 1;
    bool avx512vl     = (info7[1] >> 31) & 1;
    bool avx512vbmi   = (info7[2] >> 1)  & 1;
    bool avx512vbmi2  = (info7[2] >> 6)  & 1;
    bool gfni         = (info7[2] >> 8)  & 1;
    bool avx512bitalg = (info7[2] >> 12) & 1;
    bool avx512vpopcnt= (info7[2] >> 14) & 1;
    std::printf("CPUID: AVX512F=%d BW=%d VL=%d VBMI=%d VBMI2=%d GFNI=%d BITALG=%d VPOPCNTDQ=%d\n",
        avx512f, avx512bw, avx512vl, avx512vbmi, avx512vbmi2, gfni, avx512bitalg, avx512vpopcnt);

    // Empirically verify exact bit-mapping of _mm512_gf2p8affine_epi64_epi8(x, A, imm8)!
    // Put A = 0x01ULL (byte 0 = 0x01, bytes 1..7 = 0) and x = 0x01 (bit 0 set).
    // Intel SDM: output bit (7 - i) = parity(x & A_byte[i]) ^ imm8_bit[7 - i]
    // So A_byte[0] = 0x01 should set output bit 7 (0x80)!
    uint64_t A_row0 = 0x01ULL; // byte 0 = 0x01
    __m512i vx = _mm512_set1_epi8(0x01);
    __m512i vA = _mm512_set1_epi64(static_cast<long long>(A_row0));
    __m512i vy = _mm512_gf2p8affine_epi64_epi8(vx, vA, 0);
    alignas(64) uint8_t out[64];
    _mm512_store_si512(out, vy);
    std::printf("GF2P8AFFINE probe: x=0x01, A=0x0000000000000001 -> out=0x%02X (expected 0x80)\n", out[0]);

    // Test identity matrix: row i (controlling out bit 7-i) must select input bit 7-i => A_byte[i] = 1 << (7-i)
    // i=0 -> 0x80, i=1 -> 0x40, ..., i=7 -> 0x01 => little-endian uint64 = 0x0102040810204080ULL
    uint64_t A_id = 0x0102040810204080ULL;
    __m512i vx2 = _mm512_set1_epi8(static_cast<char>(0xA5));
    __m512i vy2 = _mm512_gf2p8affine_epi64_epi8(vx2, _mm512_set1_epi64(static_cast<long long>(A_id)), 0x3C);
    _mm512_store_si512(out, vy2);
    std::printf("GF2P8AFFINE id^0x3C: x=0xA5 -> out=0x%02X (expected 0x%02X)\n", out[0], 0xA5 ^ 0x3C);

    // Test _mm512_popcnt_epi8 (AVX512BITALG)
    __m512i vp = _mm512_popcnt_epi8(vx2);
    _mm512_store_si512(out, vp);
    std::printf("VPOPCNTB(0xA5) = %d (expected 4)\n", out[0]);
    return 0;
}
