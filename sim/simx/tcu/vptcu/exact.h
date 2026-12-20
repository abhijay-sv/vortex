// exact.h - wide fixed-point accumulator used for single-rounding and the exact reference.
#pragma once
#include <cassert>
#include <cstdint>

namespace vptcu {

// Two's-complement fixed-point number; bit 0 weighs 2^LSB. 768 bits covers every product and
// sum of the supported formats (including MX scales) exactly, so rounding it is exact.
struct BigFix {
  static constexpr int NL = 24;  // 32-bit limbs
  static constexpr int LSB = -400;
  uint32_t w[NL] = {};

  // this += (neg ? -1 : 1) * mag * 2^exp
  void add(uint64_t mag, int exp, bool neg) {
    if (!mag) return;
    int off = exp - LSB;
    assert(off >= 0 && off / 32 + 2 < NL);
    uint32_t t[NL] = {};
    unsigned __int128 v = (unsigned __int128)mag << (off % 32);
    for (int i = 0; i < 3; ++i) t[off / 32 + i] = (uint32_t)(v >> (32 * i));
    uint64_t c = neg ? 1 : 0;  // a - b == a + ~b + 1
    for (int i = 0; i < NL; ++i) {
      uint64_t s = (uint64_t)w[i] + (neg ? (uint32_t)~t[i] : t[i]) + c;
      w[i] = (uint32_t)s;
      c = s >> 32;
    }
  }

  void add_fp32(uint32_t bits) {  // finite fp32 values only
    uint32_t e = (bits >> 23) & 0xFF, f = bits & 0x7FFFFF;
    uint64_t sig = e ? (f | 0x800000u) : f;
    add(sig, (e ? (int)e : 1) - 150, bits >> 31);
  }

  bool zero() const {
    for (uint32_t x : w) if (x) return false;
    return true;
  }

  // Round to fp32, nearest-even, overflow to Inf. Caller handles exact zero.
  uint32_t to_fp32() const {
    uint32_t m[NL];
    bool s = w[NL - 1] >> 31;
    uint64_t c = 1;
    for (int i = 0; i < NL; ++i) {
      uint64_t x = (uint64_t)(s ? ~w[i] : w[i]) + (s ? c : 0);
      m[i] = (uint32_t)x;
      c = x >> 32;
    }
    auto bit = [&](int p) -> uint32_t { return p < 0 ? 0 : (m[p / 32] >> (p % 32)) & 1; };
    int p = NL * 32 - 1;
    while (p >= 0 && !bit(p)) --p;
    if (p < 0) return 0;
    int e = p + LSB;  // exponent of the leading one
    uint32_t sign = s ? 0x80000000u : 0;
    if (e > 127) return sign | 0x7F800000u;
    int q = (e >= -126) ? p - 23 : -149 - LSB;  // position of the result's last kept bit
    uint32_t sig = 0;
    for (int i = 23; i >= 0; --i) sig = (sig << 1) | bit(q + i);
    uint32_t guard = bit(q - 1), sticky = 0;
    for (int i = q - 2; i >= 0 && !sticky; --i) sticky |= bit(i);
    uint32_t rup = guard & (sticky | (sig & 1));
    uint32_t code = (e >= -126 ? (uint32_t)(e + 126) << 23 : 0) + sig + rup;
    return sign | code;
  }
};

}  // namespace vptcu
