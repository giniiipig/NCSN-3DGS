#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void add_one(int* value) {
    ++*value;
}

int main() {
    int value = 41;
    int* device_value = nullptr;
    check(cudaMalloc(&device_value, sizeof(value)));
    check(cudaMemcpy(device_value, &value, sizeof(value), cudaMemcpyHostToDevice));
    add_one<<<1, 1>>>(device_value);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(&value, device_value, sizeof(value), cudaMemcpyDeviceToHost));
    check(cudaFree(device_value));
    std::printf("CUDA compiler smoke test: %d (expected 42)\n", value);
    return value == 42 ? EXIT_SUCCESS : EXIT_FAILURE;
}
