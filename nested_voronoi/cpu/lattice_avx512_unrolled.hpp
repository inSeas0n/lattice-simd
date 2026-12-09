#pragma once
#include <immintrin.h>

namespace lattice_avx512_unrolled {
static inline void mul_G_E8_avx512(const __m512i r[8], __m512i v0[8]) {
    v0[0] = r[0];
    v0[1] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1));
    v0[2] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[2], 1));
    v0[3] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[3], 1));
    v0[4] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[4], 1));
    v0[5] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[5], 1));
    v0[6] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[6], 1));
    v0[7] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[2], 1), _mm512_slli_epi16(r[3], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[4], 1), _mm512_slli_epi16(r[5], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[6], 1), _mm512_slli_epi16(r[7], 2))));
}

static inline void mul_G_BW16_avx512(const __m512i r[16], __m512i v0[16]) {
    v0[0] = r[0];
    v0[1] = r[1];
    v0[2] = r[2];
    v0[3] = _mm512_add_epi16(_mm512_add_epi16(r[0], r[1]), _mm512_add_epi16(r[2], _mm512_slli_epi16(r[3], 1)));
    v0[4] = r[4];
    v0[5] = _mm512_add_epi16(_mm512_add_epi16(r[0], r[1]), _mm512_add_epi16(r[4], _mm512_slli_epi16(r[5], 1)));
    v0[6] = _mm512_add_epi16(_mm512_add_epi16(r[0], r[2]), _mm512_add_epi16(r[4], _mm512_slli_epi16(r[6], 1)));
    v0[7] = _mm512_add_epi16(_mm512_add_epi16(r[1], r[2]), _mm512_add_epi16(r[4], _mm512_slli_epi16(r[7], 1)));
    v0[8] = r[8];
    v0[9] = _mm512_add_epi16(_mm512_add_epi16(r[0], r[1]), _mm512_add_epi16(r[8], _mm512_slli_epi16(r[9], 1)));
    v0[10] = _mm512_add_epi16(_mm512_add_epi16(r[0], r[2]), _mm512_add_epi16(r[8], _mm512_slli_epi16(r[10], 1)));
    v0[11] = _mm512_add_epi16(_mm512_add_epi16(r[1], r[2]), _mm512_add_epi16(r[8], _mm512_slli_epi16(r[11], 1)));
    v0[12] = _mm512_add_epi16(_mm512_add_epi16(r[0], r[4]), _mm512_add_epi16(r[8], _mm512_slli_epi16(r[12], 1)));
    v0[13] = _mm512_add_epi16(_mm512_add_epi16(r[1], r[4]), _mm512_add_epi16(r[8], _mm512_slli_epi16(r[13], 1)));
    v0[14] = _mm512_add_epi16(_mm512_add_epi16(r[2], r[4]), _mm512_add_epi16(r[8], _mm512_slli_epi16(r[14], 1)));
    v0[15] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], r[1]), _mm512_add_epi16(r[2], _mm512_slli_epi16(r[3], 1))), _mm512_add_epi16(_mm512_add_epi16(r[4], _mm512_slli_epi16(r[5], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[6], 1), _mm512_slli_epi16(r[7], 1)))), _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[8], _mm512_slli_epi16(r[9], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[10], 1), _mm512_slli_epi16(r[11], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[12], 1), _mm512_slli_epi16(r[13], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[14], 1), _mm512_slli_epi16(r[15], 2)))));
}

static inline void mul_G_L24_avx512(const __m512i r[24], __m512i v0[24]) {
    v0[0] = r[0];
    v0[1] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1));
    v0[2] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[2], 1));
    v0[3] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[3], 1));
    v0[4] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[4], 1));
    v0[5] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[5], 1));
    v0[6] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[6], 1));
    v0[7] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[2], 1), _mm512_slli_epi16(r[3], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[4], 1), _mm512_slli_epi16(r[5], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[6], 1), _mm512_slli_epi16(r[7], 2))));
    v0[8] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[8], 1));
    v0[9] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[9], 1));
    v0[10] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[10], 1));
    v0[11] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[2], 1), _mm512_slli_epi16(r[3], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[8], 1), _mm512_slli_epi16(r[9], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[10], 1), _mm512_slli_epi16(r[11], 2))));
    v0[12] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[12], 1));
    v0[13] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[5], 1), _mm512_slli_epi16(r[6], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[9], 1), _mm512_slli_epi16(r[10], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[12], 1), _mm512_slli_epi16(r[13], 2))));
    v0[14] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[2], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[4], 1), _mm512_slli_epi16(r[5], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[8], 1), _mm512_slli_epi16(r[9], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[12], 1), _mm512_slli_epi16(r[14], 2))));
    v0[15] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[3], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[4], 1), _mm512_slli_epi16(r[6], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[8], 1), _mm512_slli_epi16(r[10], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[12], 1), _mm512_slli_epi16(r[15], 2))));
    v0[16] = _mm512_add_epi16(r[0], _mm512_slli_epi16(r[16], 1));
    v0[17] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[2], 1), _mm512_slli_epi16(r[4], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[5], 1), _mm512_slli_epi16(r[9], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[10], 1), _mm512_slli_epi16(r[16], 1)))), _mm512_slli_epi16(r[17], 2));
    v0[18] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[4], 1), _mm512_slli_epi16(r[6], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[8], 1), _mm512_slli_epi16(r[9], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[16], 1), _mm512_slli_epi16(r[18], 2))));
    v0[19] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[3], 1), _mm512_slli_epi16(r[5], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[6], 1), _mm512_slli_epi16(r[8], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[10], 1), _mm512_slli_epi16(r[16], 1)))), _mm512_slli_epi16(r[19], 2));
    v0[20] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[1], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[2], 1), _mm512_slli_epi16(r[3], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[4], 1), _mm512_slli_epi16(r[8], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[12], 1), _mm512_slli_epi16(r[16], 1)))), _mm512_slli_epi16(r[20], 2));
    v0[21] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[3], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[4], 1), _mm512_slli_epi16(r[5], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[6], 1), _mm512_slli_epi16(r[9], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[12], 1), _mm512_slli_epi16(r[16], 1)))), _mm512_slli_epi16(r[21], 2));
    v0[22] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[2], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[3], 1), _mm512_slli_epi16(r[5], 1))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[10], 1), _mm512_slli_epi16(r[12], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[16], 1), _mm512_slli_epi16(r[22], 2))));
    v0[23] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(r[0], _mm512_slli_epi16(r[0], 2)), _mm512_slli_epi16(r[2], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[6], 1), _mm512_slli_epi16(r[7], 2))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[8], 1), _mm512_slli_epi16(r[9], 1)), _mm512_add_epi16(_mm512_slli_epi16(r[10], 1), _mm512_slli_epi16(r[11], 2)))), _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[12], 1), _mm512_slli_epi16(r[13], 2)), _mm512_add_epi16(_mm512_slli_epi16(r[14], 2), _mm512_slli_epi16(r[15], 2))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[16], 1), _mm512_slli_epi16(r[17], 2)), _mm512_add_epi16(_mm512_slli_epi16(r[18], 2), _mm512_slli_epi16(r[19], 2))))), _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(r[20], 2), _mm512_slli_epi16(r[21], 2)), _mm512_add_epi16(_mm512_slli_epi16(r[22], 2), _mm512_slli_epi16(r[23], 3))));
}

} // namespace lattice_avx512_unrolled
