#ifndef FRACTAL_CUDA_H
#define FRACTAL_CUDA_H

#include <cstdint>

// Reserva los buffers de device y sube la paleta de colores a memoria
// constante de la GPU. Llamar una sola vez al inicio del programa.
void burning_ship_cuda_init(uint32_t width, uint32_t height);

// Libera los buffers de device. Llamar una sola vez antes de salir.
void burning_ship_cuda_cleanup();

// Calcula el fractal completo (todas las filas/columnas) en la GPU y
// copia el resultado a pixel_buffer (host, tamano width*height).
// tambien copia a local_hist (host, 16 enteros) el histograma de
// iteraciones acumulado por todos los hilos.
void burning_ship_cuda(
    int max_iteraciones,
    double x_min, double y_min, double x_max, double y_max,
    uint32_t width, uint32_t height,
    uint32_t* pixel_buffer,
    int* local_hist);

#endif
