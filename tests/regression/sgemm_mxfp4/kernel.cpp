#include <vx_spawn2.h>
#include "common.h"

static inline float e2m1_to_float(uint8_t val) {
  val &= 0x0fu;
  uint32_t sign  = (uint32_t)(val >> 3) & 1u;
  uint32_t exp2  = (uint32_t)(val >> 1) & 0x3u;
  uint32_t mant1 = (uint32_t)(val)      & 0x1u;
  uint32_t bits;
  if (exp2 == 0x3u) {
    bits = (sign << 31) | 0x7FC00000u;
  } else if (exp2 == 0u) {
    if (mant1 == 0u) {
      bits = sign << 31;
    } else {
      bits = (sign << 31) | (126u << 23);
    }
  } else {
    bits = (sign << 31) | ((exp2 + 126u) << 23) | (mant1 << 22u);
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
    float a = e2m1_to_float(A_val[row * size + k]) * a_scale;
    float b = e2m1_to_float(B_val[k * size + col]) * e8m0_to_float(B_sf[k]);
    sum += a * b;
  }
  C[row * size + col] = sum;
}
