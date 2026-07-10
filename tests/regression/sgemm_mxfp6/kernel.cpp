#include <vx_spawn2.h>
#include "common.h"

static inline float e3m2_to_float(uint8_t val) {
  val &= 0x3fu;
  uint32_t sign  = (uint32_t)(val >> 5) & 1u;
  uint32_t exp3  = (uint32_t)(val >> 2) & 0x7u;
  uint32_t mant2 = (uint32_t)(val)      & 0x3u;
  uint32_t bits;
  if (exp3 == 0x7u) {
    bits = (sign << 31) | 0x7FC00000u;
  } else if (exp3 == 0u) {
    if (mant2 == 0u) {
      bits = sign << 31;
    } else {
      uint32_t lz    = (uint32_t)__builtin_clz(mant2) - 30u;
      uint32_t fp32_exp  = 127u - 3u - lz;
      uint32_t remaining = mant2 & ((1u << (1u - lz)) - 1u);
      uint32_t fp32_mant = remaining << (22u + lz);
      bits = (sign << 31) | (fp32_exp << 23) | fp32_mant;
    }
  } else {
    bits = (sign << 31) | ((exp3 + 124u) << 23) | (mant2 << 21u);
  }
  float result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
}

static inline float e8m0_to_float(uint8_t sf) {
  uint32_t bits = (uint32_t)sf << 23;
  float result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto A_val = reinterpret_cast<const uint8_t*>(arg->A_val_addr);
  auto A_sf  = reinterpret_cast<const uint8_t*>(arg->A_sf_addr);
  auto B_val = reinterpret_cast<const uint8_t*>(arg->B_val_addr);
  auto B_sf  = reinterpret_cast<const uint8_t*>(arg->B_sf_addr);
  auto C     = reinterpret_cast<float*>(arg->C_addr);
  uint32_t size = arg->size;

  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  float a_scale = e8m0_to_float(A_sf[row]);
  float sum = 0.0f;
  for (uint32_t k = 0; k < size; ++k) {
    float a = e3m2_to_float(A_val[row * size + k]) * a_scale;
    float b = e3m2_to_float(B_val[k * size + col]) * e8m0_to_float(B_sf[k]);
    sum += a * b;
  }
  C[row * size + col] = sum;
}
