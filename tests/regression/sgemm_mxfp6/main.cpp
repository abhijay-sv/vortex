#include <vortex2.h>
#include "common.h"
#include "rvfloats.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {
const char* kernel_file = "kernel.vxbin";
uint32_t    size        = 64;

void parse_args(int argc, char** argv) {
    int c;
    while ((c = getopt(argc, argv, "n:k:h")) != -1) {
        switch (c) {
            case 'n': size        = std::atoi(optarg); break;
            case 'k': kernel_file = optarg;            break;
            default:
                std::cout << "Usage: [-k kernel] [-n size] [-h]" << std::endl;
                std::exit(c == 'h' ? 0 : -1);
        }
    }
}

void matmul_ref(float* out,
                const uint8_t* A_val, const uint8_t* A_sf,
                const uint8_t* B_val, const uint8_t* B_sf,
                uint32_t n) {
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t c = 0; c < n; ++c) {
            float s = 0.0f;
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t a_bits = rv_mxfp6e3m2tof_s(A_val[r*n+k], A_sf[r], 0, nullptr);
                uint32_t b_bits = rv_mxfp6e3m2tof_s(B_val[k*n+c], B_sf[k], 0, nullptr);
                float a, b;
                std::memcpy(&a, &a_bits, 4);
                std::memcpy(&b, &b_bits, 4);
                s += a * b;
            }
            out[r*n + c] = s;
        }
    }
}
}

int main(int argc, char** argv) {
    parse_args(argc, argv);
    std::srand(50);

    const uint32_t size_sq = size * size;
    std::cout << "sgemm_mxfp6: " << size << "x" << size << std::endl;

    std::vector<float> h_A_fp32(size_sq), h_B_fp32(size_sq);
    for (uint32_t i = 0; i < size_sq; ++i) {
        h_A_fp32[i] = (float)std::rand() / RAND_MAX * 2.0f - 1.0f;
        h_B_fp32[i] = (float)std::rand() / RAND_MAX * 2.0f - 1.0f;
    }

    std::vector<uint8_t> h_A_val(size_sq), h_A_sf(size);
    std::vector<uint8_t> h_B_val(size_sq), h_B_sf(size);
    for (uint32_t r = 0; r < size; ++r) {
        h_A_sf[r] = rv_quantize_mxfp6e3m2(h_A_fp32.data() + r*size, h_A_val.data() + r*size, size);
        h_B_sf[r] = rv_quantize_mxfp6e3m2(h_B_fp32.data() + r*size, h_B_val.data() + r*size, size);
    }

    vx_device_h dev = nullptr;
    CHECK(vx_device_open(0, &dev));

    vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
    vx_queue_h q = nullptr;
    CHECK(vx_queue_create(dev, &qi, &q));

    const uint32_t global_dim[2] = {size, size};
    uint32_t grid[2], block[2];
    CHECK(vx_device_max_occupancy_grid(dev, 2, global_dim, grid, block));
    if ((size % block[0]) || (size % block[1])) {
        std::cerr << "matrix size " << size << " must divide block "
                  << block[0] << "x" << block[1] << std::endl;
        return -1;
    }

    vx_buffer_h A_val_buf=nullptr, A_sf_buf=nullptr;
    vx_buffer_h B_val_buf=nullptr, B_sf_buf=nullptr;
    vx_buffer_h C_buf=nullptr;
    CHECK(vx_buffer_create(dev, size_sq,               VX_MEM_READ,  &A_val_buf));
    CHECK(vx_buffer_create(dev, size,                  VX_MEM_READ,  &A_sf_buf));
    CHECK(vx_buffer_create(dev, size_sq,               VX_MEM_READ,  &B_val_buf));
    CHECK(vx_buffer_create(dev, size,                  VX_MEM_READ,  &B_sf_buf));
    CHECK(vx_buffer_create(dev, size_sq*sizeof(float), VX_MEM_WRITE, &C_buf));

    vx_module_h mod = nullptr;
    vx_kernel_h kern = nullptr;
    CHECK(vx_module_load_file(dev, kernel_file, &mod));
    CHECK(vx_module_get_kernel(mod, "main", &kern));

    kernel_arg_t kernel_arg{};
    kernel_arg.size = size;
    CHECK(vx_buffer_address(A_val_buf, &kernel_arg.A_val_addr));
    CHECK(vx_buffer_address(A_sf_buf,  &kernel_arg.A_sf_addr));
    CHECK(vx_buffer_address(B_val_buf, &kernel_arg.B_val_addr));
    CHECK(vx_buffer_address(B_sf_buf,  &kernel_arg.B_sf_addr));
    CHECK(vx_buffer_address(C_buf,     &kernel_arg.C_addr));

    CHECK(vx_enqueue_write(q, A_val_buf, 0, h_A_val.data(), size_sq, 0,nullptr,nullptr));
    CHECK(vx_enqueue_write(q, A_sf_buf,  0, h_A_sf.data(),  size,    0,nullptr,nullptr));
    CHECK(vx_enqueue_write(q, B_val_buf, 0, h_B_val.data(), size_sq, 0,nullptr,nullptr));
    CHECK(vx_enqueue_write(q, B_sf_buf,  0, h_B_sf.data(),  size,    0,nullptr,nullptr));

    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel      = kern;
    li.args_host   = &kernel_arg;
    li.args_size   = sizeof(kernel_arg);
    li.ndim        = 2;
    li.grid_dim[0] = grid[0];  li.grid_dim[1] = grid[1];
    li.block_dim[0]= block[0]; li.block_dim[1]= block[1];

    std::vector<float> h_C(size_sq);
    vx_event_h launch_ev=nullptr, read_ev=nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(q, h_C.data(), C_buf, 0, size_sq*sizeof(float),
                          1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));

    std::vector<float> h_ref(size_sq);
    matmul_ref(h_ref.data(),
               h_A_val.data(), h_A_sf.data(),
               h_B_val.data(), h_B_sf.data(), size);

    const float atol = 0.5f;
    const float rtol = 0.01f;
    int errors = 0;
    for (uint32_t i = 0; i < size_sq; ++i) {
        float ref  = h_ref[i];
        float got  = h_C[i];
        float diff = std::fabs(ref - got);
        if (diff > atol + rtol * std::fabs(ref)) {
            if (errors < 16)
                std::printf("*** [%u] expected=%f actual=%f\n", i, ref, got);
            ++errors;
        }
    }

    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(C_buf);
    vx_buffer_release(B_sf_buf);
    vx_buffer_release(B_val_buf);
    vx_buffer_release(A_sf_buf);
    vx_buffer_release(A_val_buf);
    vx_kernel_release(kern);
    vx_module_release(mod);
    vx_queue_release(q);
    vx_device_dump_perf(dev, stdout);
    vx_device_release(dev);

    if (errors) {
        std::cout << "Found " << errors << " errors!\nFAILED!" << std::endl;
        return errors;
    }
    std::cout << "PASSED!" << std::endl;
    return 0;
}
