#include "fractal_burning_ship.h"
#include "palette.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Equivalente al color_ramp de palette.cpp pero en memoria constante
// del device (misma logica, ahora accesible desde el kernel).
__constant__ uint32_t d_color_ramp[PALETTE_SIZE];

// Buffers de device, reservados una vez en burning_ship_cuda_init()
// y reutilizados en cada frame para no pagar el costo de cudaMalloc
// dentro del loop de render.
static uint32_t* d_pixel_buffer = nullptr;
static int* d_histogram = nullptr;
static size_t d_pixel_buffer_bytes = 0;

#define CUDA_CHECK(expr) \
    do { \
        cudaError_t _err = (expr); \
        if (_err != cudaSuccess) { \
            fprintf(stderr, "CUDA error en %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        } \
    } while (0)

// Misma logica que acotado_2() de la version MPI:
// dados c=(x,y) y z0=0, itera Zn+1 = (|Re(Zn)|, |Im(Zn)|)^2 + c
// hasta escapar (|Z|^2>=4) o llegar a max_iteraciones.
__device__ uint32_t acotado_2_device(int max_iteraciones, double x, double y, int* hist) {
    int iter = 1;

    double zr = 0.0;
    double zi = 0.0;

    while (iter < max_iteraciones && (zr * zr + zi * zi) < 4.0) {
        double zr_abs = fabs(zr);
        double zi_abs = fabs(zi);

        double dr = zr_abs * zr_abs - zi_abs * zi_abs + x;
        double di = 2.0 * zr_abs * zi_abs + y;

        zr = dr;
        zi = di;

        iter++;
    }

    // histograma de 16 buckets (igual que en la version MPI), con
    // clamp defensivo por si iter llega exactamente a max_iteraciones
    // (evita escribir fuera de los 16 buckets).
    int bucket = iter * 16 / max_iteraciones;
    if (bucket > 15) bucket = 15;
    atomicAdd(&hist[bucket], 1);

    if (iter < max_iteraciones) {
        int index = iter % PALETTE_SIZE;
        return d_color_ramp[index];
    }

    return 0xFF000000; // negro
}

// Un hilo CUDA por pixel: (i,j) = (columna, fila). Esto reemplaza el
// reparto de filas por rank_start/row_end de la version MPI: en vez
// de repartir filas entre procesos, se reparte cada pixel entre hilos.
__global__ void burning_ship_kernel(
    int max_iteraciones,
    double x_min, double y_min, double x_max, double y_max,
    uint32_t width, uint32_t height,
    uint32_t* pixel_buffer,
    int* hist) {

    int i = blockIdx.x * blockDim.x + threadIdx.x; // columna
    int j = blockIdx.y * blockDim.y + threadIdx.y; // fila

    if (i >= width || j >= height) return;

    double dx = (x_max - x_min) / width;
    double dy = (y_max - y_min) / height;

    // z = x+yi = (x,y)
    double x = x_min + i * dx;
    double y = y_max - j * dy;

    uint32_t color = acotado_2_device(max_iteraciones, x, y, hist);

    pixel_buffer[j * width + i] = color;
}

void burning_ship_cuda_init(uint32_t width, uint32_t height) {
    CUDA_CHECK(cudaMemcpyToSymbol(d_color_ramp, color_ramp.data(), PALETTE_SIZE * sizeof(uint32_t)));

    d_pixel_buffer_bytes = (size_t)width * (size_t)height * sizeof(uint32_t);
    CUDA_CHECK(cudaMalloc(&d_pixel_buffer, d_pixel_buffer_bytes));
    CUDA_CHECK(cudaMalloc(&d_histogram, 16 * sizeof(int)));
}

void burning_ship_cuda_cleanup() {
    if (d_pixel_buffer) CUDA_CHECK(cudaFree(d_pixel_buffer));
    if (d_histogram) CUDA_CHECK(cudaFree(d_histogram));
    d_pixel_buffer = nullptr;
    d_histogram = nullptr;
}

void burning_ship_cuda(
    int max_iteraciones,
    double x_min, double y_min, double x_max, double y_max,
    uint32_t width, uint32_t height,
    uint32_t* pixel_buffer,
    int* local_hist) {

    CUDA_CHECK(cudaMemset(d_histogram, 0, 16 * sizeof(int)));

    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );

    burning_ship_kernel<<<grid, block>>>(
        max_iteraciones, x_min, y_min, x_max, y_max,
        width, height, d_pixel_buffer, d_histogram);

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(pixel_buffer, d_pixel_buffer, d_pixel_buffer_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(local_hist, d_histogram, 16 * sizeof(int), cudaMemcpyDeviceToHost));
}
