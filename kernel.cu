#include <iostream>
#include <cstdio>
#include <cmath>

__global__
void prodcuto_enterono_kernel(float* U, float* V, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        int i = idx / n; // fila
        int j = idx % n; // columna
        result[idx] = U[i] * V[j];
    }
}
//inicializar vectores y kernel
extern "C"
void producto_externo(float* U, float* V, float* result, int n) {
    // capacidad de cada bloque
    int threads_per_block = 1024;
    // numero de bloques 
    int blocks_per_grid = std::ceil((float) (n * n) / threads_per_block);
    // ejecutar 
    prodcuto_enterono_kernel<<<blocks_per_grid, threads_per_block>>>(U, V, result, n);

}





/*
Escribir un programa utilizando CUDA para calcular el producto externo de dos vectores 
(outer product).
Si se tienen dos vectores  U = (u1, u2 , u3, ..., un) y V=(v1, v2, v3, ..., vn), el 
producto externo es la matriz:
Utilizar un grid (malla) 1D con n*n hilos para el cálculo
*/