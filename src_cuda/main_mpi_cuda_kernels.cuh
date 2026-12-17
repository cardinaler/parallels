#ifndef MAIN_MPI_CUDA_KERNELS_CUH
#define MAIN_MPI_CUDA_KERNELS_CUH

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace mpi_cuda {

constexpr int THREADS = 256;
constexpr int WARP = 32;

struct Grid {
    int M, N, nx, ny, first_x, first_y;
    size_t stride;
    double A1, B1, A2, B2, h1, h2, eps, inv_h1_sq, inv_h2_sq, area;
};

// Локальное w[i][j] соответствует глобальному узлу
// (first_x+i-1, first_y+j-1). Индексы 0 и nx+1/ny+1 — halo.
__device__ inline size_t at(int i, int j, const Grid &g)
{
    return size_t(i) * g.stride + size_t(j);
}

__device__ inline bool inside(double x, double y)
{
    return (y * y < x) && (x < 1);
}

// Геометрическая аппроксимация в точности повторяет main_cuda.cu.
// Здесь i и j — глобальные индексы узла, а не локальные индексы MPI.
__device__ inline double cell_area(int i, int j, const Grid &g)
{
    double xa = g.A1 + i * g.h1 - g.h1 / 2;
    double xb = g.A1 + i * g.h1 + g.h1 / 2;
    double ya = g.A2 + j * g.h2 + g.h2 / 2;
    double yb = g.A2 + j * g.h2 - g.h2 / 2;
    double s = 0.0;
    if (ya <= 0 && yb <= 0) {
        ya = -ya;
        yb = -yb;
        double tmp = ya;
        ya = yb;
        yb = tmp;
    }
    bool t1 = inside(xa, ya), t2 = inside(xb, ya);
    bool t3 = inside(xa, yb), t4 = inside(xb, yb);
    if (!t1 && !t2 && !t3 && t4)
        s = (xb - yb * yb) * (sqrt(xb) - yb) / 2;
    else if (!t1 && t2 && !t3 && t4)
        s = (xb - yb * yb + xb - ya * ya) * (ya - yb) / 2;
    else if (!t1 && t2 && t3 && t4)
        s = (xb - xa) * (ya - yb) - (ya - sqrt(xa)) * (ya * ya - xa) / 2;
    else if (!t1 && !t2 && t3 && t4)
        s = (sqrt(xa) - yb + sqrt(xb) - yb) * (xb - xa) / 2;
    else if (!t1 && !t2 && t3 && !t4)
        s = (sqrt(xa) - yb + 1 - yb) * (1 - xa) / 2;
    else if (t1 && !t2 && t3 && !t4)
        s = (1 - xa) * (ya - yb);
    else if (t1 && t2 && t3 && t4)
        s = (xb - xa) * (ya - yb);
    return s;
}

__device__ inline double phi(double x, double y)
{
    return sin(x + y);
}

__device__ inline double apply_A(const double *w, const double *Q,
                                size_t k, const Grid &g)
{
    return -(w[k + g.stride] - 2 * w[k] + w[k - g.stride]) * g.inv_h1_sq
           -(w[k + 1] - 2 * w[k] + w[k - 1]) * g.inv_h2_sq
           + Q[k] * w[k];
}

// Одна сумма на warp. Все 32 нити вызывают каждый shuffle, включая нити
// без элементов массива. Блок должен содержать 32 или 256 нитей.
// __shfl_down_sync(double) доступен в CUDA 9.1 для compute capability 3.x+.
// Shared memory и атомарные операции не используются.
__device__ inline void emit_warp_sum(double value, double *partial)
{
    int lane = int(threadIdx.x) & (WARP - 1);
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        double other = __shfl_down_sync(0xffffffffu, value, offset, WARP);
        if (lane + offset < WARP)
            value += other;
    }
    if (lane == 0) {
        size_t warp = size_t(blockIdx.x) * (blockDim.x / WARP)
                      + threadIdx.x / WARP;
        partial[warp] = value;
    }
}

__global__ void init_fields(double *Q, double *B, Grid g, size_t count)
{
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        int i = int(k / g.ny) + 1, j = int(k % g.ny) + 1;
        int gi = g.first_x + i - 1, gj = g.first_y + j - 1;
        size_t pos = at(i, j, g);
        double x = g.A1 + gi * g.h1, y = g.A2 + gj * g.h2;
        Q[pos] = (1 / g.area) * (g.area - cell_area(gi, gj, g)) / (g.eps * g.eps);
        double b = 1 + Q[pos] * phi(x, y);
        // Известные значения внешней границы прямоугольника перенесены в B.
        if (gi == 1) b += phi(g.A1, y) * g.inv_h1_sq;
        if (gj == 1) b += phi(x, g.A2) * g.inv_h2_sq;
        if (gi == g.M - 1) b += phi(g.B1, y) * g.inv_h1_sq;
        if (gj == g.N - 1) b += phi(x, g.B2) * g.inv_h2_sq;
        B[pos] = b;
    }
}

__global__ void residual_q2(const double *w, const double *Q, const double *B,
                            double *z, double *partial, Grid g, size_t count)
{
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        int i = int(k / g.ny) + 1, j = int(k % g.ny) + 1;
        size_t pos = at(i, j, g);
        double r = B[pos] - apply_A(w, Q, pos, g);
        double value = r / (2 * g.inv_h1_sq + 2 * g.inv_h2_sq + Q[pos]);
        z[pos] = value;
        sum += g.area * r * value;
    }
    emit_warp_sum(sum, partial);
}

__global__ void direction(double *p, const double *z, double beta,
                          Grid g, size_t count)
{
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        int i = int(k / g.ny) + 1, j = int(k % g.ny) + 1;
        size_t pos = at(i, j, g);
        p[pos] = z[pos] + beta * p[pos];
    }
}

__global__ void ap_q3(const double *p, const double *Q, double *partial,
                     Grid g, size_t count)
{
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        int i = int(k / g.ny) + 1, j = int(k % g.ny) + 1;
        size_t pos = at(i, j, g);
        sum += g.area * apply_A(p, Q, pos, g) * p[pos];
    }
    emit_warp_sum(sum, partial);
}

__global__ void update_loss(double *w, const double *p, double alpha,
                            double *partial, Grid g, size_t count)
{
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        int i = int(k / g.ny) + 1, j = int(k % g.ny) + 1;
        size_t pos = at(i, j, g);
        double step = alpha * p[pos];
        w[pos] += step;
        sum += g.area * step * step;
    }
    emit_warp_sum(sum, partial);
}

// Для count <= 32 вызывать с одним блоком из 32 нитей. Иначе постоянные
// 256 нитей оставили бы восемь partial и свёртка не дошла бы до одного числа.
// input и output — разные буферы; output имеет gridDim.x*(blockDim.x/32) чисел.
__global__ void reduce_values(const double *input, double *output, size_t count)
{
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x)
        sum += input[k];
    emit_warp_sum(sum, output);
}

// faces: [xm: ny][xp: ny][ym: nx][yp: nx]. Углы для пятиточечного
// оператора не нужны; упаковываем только собственные граничные неизвестные.
__global__ void pack_faces(const double *w, double *faces, Grid g)
{
    size_t ny = size_t(g.ny), nx = size_t(g.nx);
    size_t count = 2 * ny + 2 * nx;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        if (k < ny)
            faces[k] = w[at(1, int(k) + 1, g)];
        else if (k < 2 * ny)
            faces[k] = w[at(g.nx, int(k - ny) + 1, g)];
        else if (k < 2 * ny + nx)
            faces[k] = w[at(int(k - 2 * ny) + 1, 1, g)];
        else
            faces[k] = w[at(int(k - 2 * ny - nx) + 1, g.ny, g)];
    }
}

__global__ void unpack_faces(double *w, const double *faces, Grid g,
                             bool xm, bool xp, bool ym, bool yp)
{
    size_t ny = size_t(g.ny), nx = size_t(g.nx);
    size_t count = 2 * ny + 2 * nx;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        // MPI_PROC_NULL не записывает receive buffer: такие грани не читаем.
        if (k < ny) {
            if (xm) w[at(0, int(k) + 1, g)] = faces[k];
        } else if (k < 2 * ny) {
            if (xp) w[at(g.nx + 1, int(k - ny) + 1, g)] = faces[k];
        } else if (k < 2 * ny + nx) {
            if (ym) w[at(int(k - 2 * ny) + 1, 0, g)] = faces[k];
        } else {
            if (yp) w[at(int(k - 2 * ny - nx) + 1, g.ny + 1, g)] = faces[k];
        }
    }
}

__global__ void norm_squared(const double *w, const double *Q, const double *B,
                             double *partial, Grid g, size_t count, bool rhs_only)
{
    double sum = 0.0;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += size_t(blockDim.x) * gridDim.x) {
        int i = int(k / g.ny) + 1, j = int(k % g.ny) + 1;
        size_t pos = at(i, j, g);
        double value = rhs_only ? B[pos] : B[pos] - apply_A(w, Q, pos, g);
        sum += g.area * value * value;
    }
    emit_warp_sum(sum, partial);
}

} // namespace mpi_cuda

#endif // MAIN_MPI_CUDA_KERNELS_CUH
