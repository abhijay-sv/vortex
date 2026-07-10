#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint32_t size;
  uint64_t A_val_addr;
  uint64_t A_sf_addr;
  uint64_t B_val_addr;
  uint64_t B_sf_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
