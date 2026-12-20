// MPI + CUDA: один процесс на одну GPU, C++11, CUDA 9.1+.
// Сборка из корня: make -C src ARCH=sm_60 HOST_COMP=mpicc
// Внутри задания LSF с выделенными GPU:
//   mpiexec -np 2 ./build/prog_mpi_cuda 800 1200 result_gpu.txt
//   mpiexec -np 1 ./build/prog_mpi_cuda --memory-fraction 0.8 --max-seconds 180
// Полная справка: ./build/prog_mpi_cuda --help
// cuBLAS/cuSPARSE, shared memory, double atomicAdd не используются.

#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#include "main_mpi_cuda_kernels.cuh"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>

namespace {
using namespace mpi_cuda;
using Clock = std::chrono::steady_clock;

void cuda_check(cudaError_t status, const char *where)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}
void mpi_check(int status, const char *where)
{
    if (status != MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING];
        int length = 0;
        MPI_Error_string(status, message, &length);
        throw std::runtime_error(std::string(where) + ": " + std::string(message, length));
    }
}
#define CUDA(call) cuda_check((call), #call)
#define MPI(call) mpi_check((call), #call)

enum Metric {
    MPI_INIT, INITIALIZATION, ALLOCATION, ZEROING, SOLVE, DIAGNOSTICS,
    OUTPUT, CLEANUP, H2D, D2H, MPI_HALO, MPI_ALLREDUCE_TIME, MPI_GATHER, GPU_WAIT,
    BEFORE_FINALIZE, METRIC_COUNT
};
const char *metric_names[METRIC_COUNT] = {
    "MPI_Init", "initialization_wall", "allocation_wall", "zeroing_wall",
    "iterations_wall", "diagnostics_wall", "output_wall", "cleanup_wall",
    "host_to_device_wall", "device_to_host_wall", "MPI_halo_wall",
    "MPI_allreduce_wall", "MPI_gather_wall", "GPU_wait_wall", "total_before_report_wall"
};
struct Times { double value[METRIC_COUNT] = {}; };

enum Kernel { INIT, RESIDUAL, DIRECTION, AP, UPDATE, REDUCE, PACK, UNPACK, NORM, KERNEL_COUNT };
const char *kernel_names[KERNEL_COUNT] = {
    "init_fields", "residual_q2", "direction", "ap_q3", "update_loss",
    "reduce_values", "pack_faces", "unpack_faces", "norm_squared"
};

// Events ограничивают интервал запуска ядра (для REDUCE — серии ядер).
// Между редукциями возможны паузы запуска; время MPI в эти интервалы не входит.
// Один pending-интервал на тип ядра: перед его повторным использованием collect().
class KernelTimers {
    cudaEvent_t first[KERNEL_COUNT] = {}, last[KERNEL_COUNT] = {};
    bool pending[KERNEL_COUNT] = {};
public:
    double seconds[KERNEL_COUNT] = {};
    double calls[KERNEL_COUNT] = {};
    void create()
    {
        for (int k = 0; k < KERNEL_COUNT; ++k) {
            CUDA(cudaEventCreate(&first[k]));
            CUDA(cudaEventCreate(&last[k]));
        }
    }
    void start(Kernel k)
    {
        if (pending[k]) throw std::logic_error("Не собран предыдущий CUDA event.");
        CUDA(cudaEventRecord(first[k], 0));
    }
    void finish(Kernel k, int launches = 1)
    {
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(last[k], 0));
        pending[k] = true;
        calls[k] += launches;
    }
    void collect()
    {
        for (int k = 0; k < KERNEL_COUNT; ++k) if (pending[k]) {
            CUDA(cudaEventSynchronize(last[k]));
            float ms = 0;
            CUDA(cudaEventElapsedTime(&ms, first[k], last[k]));
            seconds[k] += double(ms) / 1000;
            pending[k] = false;
        }
    }
    void destroy()
    {
        for (int k = 0; k < KERNEL_COUNT; ++k) {
            if (first[k]) CUDA(cudaEventDestroy(first[k]));
            if (last[k]) CUDA(cudaEventDestroy(last[k]));
            first[k] = last[k] = nullptr;
        }
    }
    ~KernelTimers()
    {
        for (int k = 0; k < KERNEL_COUNT; ++k) {
            if (first[k]) cudaEventDestroy(first[k]);
            if (last[k]) cudaEventDestroy(last[k]);
        }
    }
};

struct Options {
    int M = 400, N = 600;
    double delta = 1e-6, max_seconds = 0, memory_fraction = 0;
    long long max_iters = 0;
    bool benchmark = false, help = false;
    std::string output, reference, timings;
};
long long integer(const std::string &s)
{
    size_t end = 0;
    long long n = std::stoll(s, &end);
    if (end != s.size() || n <= 0) throw std::invalid_argument("Ожидалось положительное целое: " + s);
    return n;
}
double positive(const std::string &s)
{
    size_t end = 0;
    double x = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(x) || x <= 0)
        throw std::invalid_argument("Ожидалось конечное положительное число: " + s);
    return x;
}
// Для существующих файлов проверяем также hard links. Для будущего файла
// нормализуем существующий родительский каталог: a.txt и ./a.txt совпадут.
std::string canonical_path(const std::string &path)
{
    char *resolved = realpath(path.c_str(), nullptr);
    if (resolved) {
        std::string result(resolved); std::free(resolved); return result;
    }
    size_t slash = path.find_last_of('/');
    std::string parent = slash == std::string::npos ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    resolved = realpath(parent.c_str(), nullptr);
    if (!resolved) return path; // При отсутствующем каталоге последующее open завершится ошибкой.
    std::string result = std::string(resolved) + '/' + name;
    std::free(resolved);
    return result;
}
bool same_file(const std::string &a, const std::string &b)
{
    if (a.empty() || b.empty()) return false;
    struct stat x, y;
    if (stat(a.c_str(), &x) == 0 && stat(b.c_str(), &y) == 0 &&
        x.st_dev == y.st_dev && x.st_ino == y.st_ino) return true;
    return canonical_path(a) == canonical_path(b);
}
Options parse(int argc, char **argv)
{
    Options o;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--help") { o.help = true; continue; }
        if (a == "--benchmark") { o.benchmark = true; continue; }
        if (a.compare(0, 2, "--") != 0) { pos.push_back(a); continue; }
        if (++i == argc) throw std::invalid_argument("Нет значения для " + a);
        std::string v(argv[i]);
        if (a == "--delta") o.delta = positive(v);
        else if (a == "--max-iters") o.max_iters = integer(v);
        else if (a == "--max-seconds") o.max_seconds = positive(v);
        else if (a == "--memory-fraction") o.memory_fraction = positive(v);
        else if (a == "--reference") o.reference = v;
        else if (a == "--timings") o.timings = v;
        else if (a == "--output") o.output = v;
        else throw std::invalid_argument("Неизвестный параметр " + a);
    }
    if (o.help) return o;
    if (!pos.empty()) {
        if (pos.size() != 2 && pos.size() != 3)
            throw std::invalid_argument("Укажите оба размера: M N [файл_результата].");
        long long m = integer(pos[0]), n = integer(pos[1]);
        if (m < 2 || n < 2 || m > INT_MAX - 2 || n > INT_MAX - 2)
            throw std::invalid_argument("Размеры сетки вне диапазона [2, INT_MAX-2].");
        o.M = int(m); o.N = int(n);
        if (pos.size() == 3) {
            if (!o.output.empty()) throw std::invalid_argument("Файл решения указан дважды.");
            o.output = pos[2];
        }
    }
    if (o.memory_fraction && (!pos.empty() || o.memory_fraction < 0.05 || o.memory_fraction > 0.9))
        throw std::invalid_argument("--memory-fraction: доля от 0.05 до 0.9, без явных M N.");
    if (o.benchmark && !o.max_iters && !o.max_seconds)
        throw std::invalid_argument("Для --benchmark задайте --max-iters или --max-seconds.");
    if (same_file(o.output, o.reference) || same_file(o.timings, o.output) || same_file(o.timings, o.reference))
        throw std::invalid_argument("Файлы решения, эталона и замеров должны различаться.");
    return o;
}
void help(const char *exe)
{
    std::cout << "Запуск внутри задания с выделенными GPU:\n  mpiexec -np P " << exe
      << " [M N [result.txt]] [параметры]\n"
      << "Один MPI-процесс на одну GPU; по умолчанию M=400, N=600, delta=1e-6.\n"
      << "  --delta D             Порог нормы изменения решения.\n"
      << "  --max-iters K         Ограничение числа итераций.\n"
      << "  --max-seconds S       Лимит времени итераций, проверяется между итерациями.\n"
      << "  --benchmark           Продолжать после достижения delta до лимита;\n"
      << "                        при нулевом (r,z) всё равно остановиться.\n"
      << "  --memory-fraction F   Автовыбор M:N около 2:3 под долю свободной GPU-памяти;\n"
      << "                        нельзя совмещать с явными M N.\n"
      << "  --output file         Сохранить решение (также при --memory-fraction).\n"
      << "  --reference file      Сравнить с файлом последовательной программы.\n"
      << "  --timings file.csv    Сохранить подробные замеры (min/mean/max по процессам).\n"
      << "Формат решения: M-1 строк по x, N-1 чисел по y, без внешней границы.\n"
      << "Лимит времени не включает инициализацию, диагностику и запись на диск.\n"
      << "Результат при остановке по лимиту не обязательно удовлетворяет delta.\n";
}

struct AxisBlock { int begin, cells, first, count; };
AxisBlock split_axis(int intervals, int parts, int coord)
{
    int base = intervals / parts, remainder = intervals % parts;
    AxisBlock b;
    b.begin = coord * base + std::min(coord, remainder);
    b.cells = base + (coord < remainder ? 1 : 0);
    b.first = std::max(1, b.begin);
    b.count = b.begin + b.cells - b.first;
    return b;
}
bool choose_grid(int processes, int M, int N, int dims[2])
{
    double best = std::numeric_limits<double>::infinity();
    for (int px = 1; px <= processes; ++px) {
        if (processes % px) continue;
        int py = processes / px;
        if (px >= M || py >= N) continue;
        int minx = M / px + 1, maxx = minx + (M % px != 0);
        int miny = N / py + 1, maxy = miny + (N % py != 0);
        if (2LL * minx < maxy || maxx > 2LL * miny) continue;
        double score = std::abs(std::log((double(M) / px + 1) / (double(N) / py + 1)));
        if (score < best) { best = score; dims[0] = py; dims[1] = px; }
    }
    return std::isfinite(best);
}
struct Domain { AxisBlock x, y; int xm, xp, ym, yp; };
int blocks_for(size_t n)
{
    return int(std::min(size_t(4096), (n + THREADS - 1) / THREADS));
}
size_t bytes_needed(size_t nx, size_t ny)
{
    // Пять полей с halo, две границы, два буфера редукции; без CUDA context.
    long double cells = (static_cast<long double>(nx) + 2) * (ny + 2);
    long double bytes = sizeof(double) * (5 * cells + 4 * (nx + ny) + 2 * 4096 * 8);
    if (bytes > std::numeric_limits<size_t>::max())
        throw std::invalid_argument("Переполнение размера GPU-массивов.");
    return size_t(bytes);
}

// CUDA ordinal локален для CUDA_VISIBLE_DEVICES. Если каждому рангу видна своя
// единственная GPU, каждый выбирает 0. PCI ID проверяет отсутствие общей GPU.
cudaDeviceProp select_gpu(MPI_Comm local, int world_rank)
{
    int lr, lp, count = 0;
    MPI(MPI_Comm_rank(local, &lr)); MPI(MPI_Comm_size(local, &lp));
    CUDA(cudaGetDeviceCount(&count));
    if (!count) throw std::runtime_error("Нет видимой GPU: проверьте выделение GPU в LSF.");
    if (count != 1 && count < lp)
        throw std::runtime_error("На узле больше MPI-процессов, чем видимых GPU.");
    int device = count == 1 ? 0 : lr;
    CUDA(cudaSetDevice(device));
    char pci[32] = {};
    CUDA(cudaDeviceGetPCIBusId(pci, sizeof(pci), device));
    std::vector<char> ids(size_t(lp) * sizeof(pci));
    MPI(MPI_Allgather(pci, sizeof(pci), MPI_CHAR, ids.data(), sizeof(pci), MPI_CHAR, local));
    for (int i = 0; i < lp; ++i) for (int j = i + 1; j < lp; ++j)
        if (std::strcmp(&ids[size_t(i) * sizeof(pci)], &ids[size_t(j) * sizeof(pci)]) == 0)
            throw std::runtime_error("Два MPI-процесса выбрали одну GPU. Выделите разные GPU каждому процессу.");
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, device));
    if (prop.major * 10 + prop.minor < 35 || prop.maxThreadsPerBlock < THREADS)
        throw std::runtime_error("Нужна GPU с compute capability >= 3.5 и блоками по 256 нитей.");
    CUDA(cudaFree(nullptr)); // Создать контекст до оценки свободной памяти.
    char host[MPI_MAX_PROCESSOR_NAME]; int len = 0;
    MPI(MPI_Get_processor_name(host, &len));
    std::cout << "MPI rank " << world_rank << ": " << std::string(host, len)
              << ", local rank " << lr << ", CUDA ordinal " << device << ", PCI " << pci
              << ", " << prop.name << ", CC " << prop.major << '.' << prop.minor << '\n';
    return prop;
}

void auto_grid(Options &o, int processes, size_t free_bytes)
{
    unsigned long long available = free_bytes, minimum = 0;
    MPI(MPI_Allreduce(&available, &minimum, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD));
    long double budget = o.memory_fraction * static_cast<long double>(minimum);
    long double total_points = budget * processes / (5 * sizeof(double));
    long double m = std::sqrt(total_points * 2 / 3);
    if (m > (INT_MAX - 2) / 1.5L) throw std::runtime_error("Автоматическая сетка слишком велика.");
    o.M = int(m); o.N = int(m * 1.5L);
    for (;;) {
        int dims[2];
        if (o.M < 2 || o.N < 2 || !choose_grid(processes, o.M, o.N, dims))
            throw std::runtime_error("Не удалось выбрать сетку под память и число процессов.");
        size_t nx = (o.M + size_t(dims[1]) - 1) / dims[1];
        size_t ny = (o.N + size_t(dims[0]) - 1) / dims[0];
        if (bytes_needed(nx, ny) <= budget) break;
        o.M = int(o.M * 0.99); o.N = int(o.N * 0.99);
    }
}

class Buffers {
public:
    double *w = nullptr, *p = nullptr, *z = nullptr, *Q = nullptr, *B = nullptr;
    double *partial = nullptr, *scratch = nullptr, *send_gpu = nullptr, *recv_gpu = nullptr;
    double *send_host = nullptr, *recv_host = nullptr, *scalar = nullptr;
    void allocate(size_t cells, size_t partials, size_t faces)
    {
        double **fields[] = {&w, &p, &z, &Q, &B};
        for (auto field : fields) CUDA(cudaMalloc(reinterpret_cast<void **>(field), cells * sizeof(double)));
        CUDA(cudaMalloc(reinterpret_cast<void **>(&partial), partials * sizeof(double)));
        CUDA(cudaMalloc(reinterpret_cast<void **>(&scratch), partials * sizeof(double)));
        CUDA(cudaMalloc(reinterpret_cast<void **>(&send_gpu), faces * sizeof(double)));
        CUDA(cudaMalloc(reinterpret_cast<void **>(&recv_gpu), faces * sizeof(double)));
        CUDA(cudaMallocHost(reinterpret_cast<void **>(&send_host), faces * sizeof(double)));
        CUDA(cudaMallocHost(reinterpret_cast<void **>(&recv_host), faces * sizeof(double)));
        CUDA(cudaMallocHost(reinterpret_cast<void **>(&scalar), sizeof(double)));
        std::fill(recv_host, recv_host + faces, 0.0);
    }
    void release()
    {
        double **gpu[] = {&w, &p, &z, &Q, &B, &partial, &scratch, &send_gpu, &recv_gpu};
        for (auto v : gpu) if (*v) { CUDA(cudaFree(*v)); *v = nullptr; }
        double **host[] = {&send_host, &recv_host, &scalar};
        for (auto v : host) if (*v) { CUDA(cudaFreeHost(*v)); *v = nullptr; }
    }
    ~Buffers()
    {
        double *gpu[] = {w, p, z, Q, B, partial, scratch, send_gpu, recv_gpu};
        for (auto v : gpu) if (v) cudaFree(v);
        double *host[] = {send_host, recv_host, scalar};
        for (auto v : host) if (v) cudaFreeHost(v);
    }
};

struct Solver {
    Grid g;
    Domain d;
    MPI_Comm comm;
    Buffers b;
    KernelTimers kt;
    Times &t;
    size_t count, cells, faces, partials;
    int blocks, face_blocks;
    Solver(Grid grid, Domain domain, MPI_Comm communicator, Times &times)
        : g(grid), d(domain), comm(communicator), t(times)
    {
        count = size_t(g.nx) * g.ny;
        cells = size_t(g.nx + 2) * (g.ny + 2);
        faces = 2 * size_t(g.nx) + 2 * size_t(g.ny);
        blocks = blocks_for(count); face_blocks = blocks_for(faces);
        partials = size_t(blocks) * (THREADS / WARP);
    }
    void sync()
    {
        double start = MPI_Wtime();
        CUDA(cudaDeviceSynchronize());
        t.value[GPU_WAIT] += MPI_Wtime() - start;
        kt.collect();
    }
    void init()
    {
        double start = MPI_Wtime();
        b.allocate(cells, partials, faces); kt.create();
        t.value[ALLOCATION] += MPI_Wtime() - start;
        start = MPI_Wtime();
        CUDA(cudaMemset(b.w, 0, cells * sizeof(double)));
        CUDA(cudaMemset(b.p, 0, cells * sizeof(double)));
        // z, Q и B читаются только на собственных узлах, где их запишут ядра.
        sync();
        t.value[ZEROING] += MPI_Wtime() - start;
        kt.start(INIT); init_fields<<<blocks, THREADS>>>(b.Q, b.B, g, count); kt.finish(INIT);
        sync();
    }
    void exchange(double *field)
    {
        if (d.xm == MPI_PROC_NULL && d.xp == MPI_PROC_NULL &&
            d.ym == MPI_PROC_NULL && d.yp == MPI_PROC_NULL) return;
        kt.start(PACK); pack_faces<<<face_blocks, THREADS>>>(field, b.send_gpu, g); kt.finish(PACK);
        sync(); // MPI получает только готовые данные, время ядра не входит в копирование.
        double start = MPI_Wtime();
        CUDA(cudaMemcpy(b.send_host, b.send_gpu, faces * sizeof(double), cudaMemcpyDeviceToHost));
        t.value[D2H] += MPI_Wtime() - start;
        size_t offsets[4] = {0, size_t(g.ny), 2 * size_t(g.ny), 2 * size_t(g.ny) + g.nx};
        int sizes[4] = {g.ny, g.ny, g.nx, g.nx};
        int neighbors[4] = {d.xm, d.xp, d.ym, d.yp};
        int receive_tags[4] = {1, 0, 3, 2};
        MPI_Request requests[8]; int nr = 0;
        start = MPI_Wtime();
        for (int side = 0; side < 4; ++side) if (neighbors[side] != MPI_PROC_NULL)
            MPI(MPI_Irecv(b.recv_host + offsets[side], sizes[side], MPI_DOUBLE,
                          neighbors[side], receive_tags[side], comm, &requests[nr++]));
        for (int side = 0; side < 4; ++side) if (neighbors[side] != MPI_PROC_NULL)
            MPI(MPI_Isend(b.send_host + offsets[side], sizes[side], MPI_DOUBLE,
                          neighbors[side], side, comm, &requests[nr++]));
        MPI(MPI_Waitall(nr, requests, MPI_STATUSES_IGNORE));
        t.value[MPI_HALO] += MPI_Wtime() - start;
        start = MPI_Wtime();
        CUDA(cudaMemcpy(b.recv_gpu, b.recv_host, faces * sizeof(double), cudaMemcpyHostToDevice));
        t.value[H2D] += MPI_Wtime() - start;
        kt.start(UNPACK);
        unpack_faces<<<face_blocks, THREADS>>>(field, b.recv_gpu, g,
            d.xm != MPI_PROC_NULL, d.xp != MPI_PROC_NULL, d.ym != MPI_PROC_NULL, d.yp != MPI_PROC_NULL);
        kt.finish(UNPACK);
        // Default stream упорядочивает unpack и следующий stencil.
        // Здесь нет перекрытия MPI с ядрами: Waitall намеренно завершён до H2D.
    }
    double sum()
    {
        size_t n = partials;
        double *in = b.partial, *out = b.scratch;
        int launches = 0;
        kt.start(REDUCE);
        while (n > 1) {
            int threads = n <= WARP ? WARP : THREADS;
            int nb = int((n + threads - 1) / threads);
            reduce_values<<<nb, threads>>>(in, out, n);
            CUDA(cudaGetLastError());
            n = size_t(nb) * (threads / WARP);
            std::swap(in, out); ++launches;
        }
        kt.finish(REDUCE, launches);
        sync();
        double start = MPI_Wtime();
        CUDA(cudaMemcpy(b.scalar, in, sizeof(double), cudaMemcpyDeviceToHost));
        t.value[D2H] += MPI_Wtime() - start;
        double result = 0;
        start = MPI_Wtime();
        MPI(MPI_Allreduce(b.scalar, &result, 1, MPI_DOUBLE, MPI_SUM, comm));
        t.value[MPI_ALLREDUCE_TIME] += MPI_Wtime() - start;
        return result;
    }
    double norm(bool rhs_only)
    {
        kt.start(NORM); norm_squared<<<blocks, THREADS>>>(b.w, b.Q, b.B, b.partial, g, count, rhs_only);
        kt.finish(NORM);
        double n = sum();
        if (!std::isfinite(n) || n < 0) throw std::runtime_error("Некорректная норма невязки/правой части.");
        return std::sqrt(n);
    }
};

void output_solution(Solver &s, const Options &o, const int dims[2], int rank, int processes)
{
    if (o.output.empty() && o.reference.empty()) return;
    double begin = MPI_Wtime();
    std::vector<double> local(s.count);
    s.sync();
    double start = MPI_Wtime();
    CUDA(cudaMemcpy2D(local.data(), size_t(s.g.ny) * sizeof(double),
        s.b.w + s.g.stride + 1, s.g.stride * sizeof(double),
        size_t(s.g.ny) * sizeof(double), s.g.nx, cudaMemcpyDeviceToHost));
    s.t.value[D2H] += MPI_Wtime() - start;
    std::vector<int> counts, offsets;
    std::vector<double> packed;
    if (!rank) {
        counts.resize(processes); offsets.resize(processes);
        int offset = 0;
        for (int r = 0; r < processes; ++r) {
            int c[2]; MPI(MPI_Cart_coords(s.comm, r, 2, c));
            AxisBlock x = split_axis(o.M, dims[1], c[1]);
            AxisBlock y = split_axis(o.N, dims[0], dims[0] - 1 - c[0]);
            counts[r] = x.count * y.count; offsets[r] = offset; offset += counts[r];
        }
        packed.resize(offset);
    }
    start = MPI_Wtime();
    MPI(MPI_Gatherv(local.data(), int(s.count), MPI_DOUBLE,
        rank ? nullptr : packed.data(), rank ? nullptr : counts.data(),
        rank ? nullptr : offsets.data(), MPI_DOUBLE, 0, s.comm));
    s.t.value[MPI_GATHER] += MPI_Wtime() - start;
    if (!rank) {
        std::vector<double> full(size_t(o.M - 1) * (o.N - 1));
        for (int r = 0; r < processes; ++r) {
            int c[2]; MPI(MPI_Cart_coords(s.comm, r, 2, c));
            AxisBlock x = split_axis(o.M, dims[1], c[1]);
            AxisBlock y = split_axis(o.N, dims[0], dims[0] - 1 - c[0]);
            for (int i = 0; i < x.count; ++i) for (int j = 0; j < y.count; ++j)
                full[size_t(x.first + i - 1) * (o.N - 1) + y.first + j - 1] =
                    packed[size_t(offsets[r]) + size_t(i) * y.count + j];
        }
        // Читаем эталон до записи результата; совпадающие пути запрещены parse().
        if (!o.reference.empty()) {
            std::ifstream ref(o.reference.c_str());
            if (!ref) throw std::runtime_error("Не открыт эталон " + o.reference);
            long double diff2 = 0, ref2 = 0; double maximum = 0;
            for (size_t k = 0; k < full.size(); ++k) {
                double value;
                if (!(ref >> value) || !std::isfinite(value) || !std::isfinite(full[k]))
                    throw std::runtime_error("Неверный размер/формат эталона или неконечные значения.");
                long double e = static_cast<long double>(full[k]) - value;
                diff2 += e * e; ref2 += static_cast<long double>(value) * value;
                maximum = std::max(maximum, double(std::abs(e)));
            }
            ref >> std::ws;
            if (ref.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("В эталоне есть лишние данные: проверьте M, N и формат.");
            std::cout << "Сравнение с " << o.reference << ":\n  max |GPU-CPU| = " << maximum
                      << "\n  ||GPU-CPU||_E = " << std::sqrt(s.g.area * diff2)
                      << "\n  относительная норма различия = "
                      << (ref2 > 0 ? std::sqrt(diff2 / ref2) : (diff2 == 0 ? 0 : std::numeric_limits<long double>::infinity()))
                      << "\nСравнение корректно при одинаковых сетке, формулах и критерии/числе шагов.\n";
        }
        if (!o.output.empty()) {
            if (same_file(o.output, o.reference) || same_file(o.output, o.timings))
                throw std::runtime_error("Файл решения совпадает с эталоном или файлом замеров.");
            std::ofstream out(o.output.c_str());
            if (!out) throw std::runtime_error("Не открыт файл решения " + o.output);
            out << std::setprecision(17);
            for (int i = 0; i < o.M - 1; ++i) {
                for (int j = 0; j < o.N - 1; ++j) {
                    if (j) out << ' ';
                    out << full[size_t(i) * (o.N - 1) + j];
                }
                out << '\n';
            }
            out.close();
            if (!out) throw std::runtime_error("Ошибка записи решения " + o.output);
            std::cout << "Результат сохранён: " << o.output << '\n';
        }
    }
    s.t.value[OUTPUT] += MPI_Wtime() - begin;
}

void print_timings(const Times &t, const KernelTimers &kt, const Options &o, int rank, int processes)
{
    const int n = METRIC_COUNT + 2 * KERNEL_COUNT;
    double values[n], minimum[n], maximum[n], total[n];
    std::copy(t.value, t.value + METRIC_COUNT, values);
    std::copy(kt.seconds, kt.seconds + KERNEL_COUNT, values + METRIC_COUNT);
    std::copy(kt.calls, kt.calls + KERNEL_COUNT, values + METRIC_COUNT + KERNEL_COUNT);
    MPI(MPI_Reduce(values, minimum, n, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD));
    MPI(MPI_Reduce(values, maximum, n, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    MPI(MPI_Reduce(values, total, n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));
    if (rank) return;
    std::ofstream csv;
    if (!o.timings.empty()) {
        // Повторяем проверку после создания решения: прежняя dangling symlink
        // теперь могла стать ссылкой на существующий файл результата.
        if (same_file(o.timings, o.output) || same_file(o.timings, o.reference))
            throw std::runtime_error("Файл замеров совпадает с решением или эталоном.");
        csv.open(o.timings.c_str());
        if (!csv) throw std::runtime_error("Не открыт файл замеров " + o.timings);
        csv << "metric,unit,min,mean,max\n" << std::setprecision(17);
    }
    std::cout << "\nПодробные замеры: min / mean / max по MPI-процессам, секунды.\n";
    for (int i = 0; i < n; ++i) {
        std::string name;
        bool count = i >= METRIC_COUNT + KERNEL_COUNT;
        if (i < METRIC_COUNT) name = metric_names[i];
        else if (!count) name = std::string("kernel_") + kernel_names[i - METRIC_COUNT];
        else name = std::string("launches_") + kernel_names[i - METRIC_COUNT - KERNEL_COUNT];
        if (!count)
            std::cout << "  " << name << ": " << minimum[i] << " / " << total[i] / processes << " / " << maximum[i] << '\n';
        if (csv.is_open()) csv << name << ',' << (count ? "launches" : "seconds") << ','
            << minimum[i] << ',' << total[i] / processes << ',' << maximum[i] << '\n';
    }
    std::cout << "Wall-этапы включают вложенные операции; их нельзя складывать с kernel/transfer/MPI.\n"
              << "Максимумы разных строк могут относиться к разным процессам.\n"
              << "GPU_wait — ожидание CPU, оно пересекается с временем ядер.\n"
              << "Обмены через CPU завершаются до следующего ядра; перекрытие не заявляется.\n";
    if (csv.is_open()) {
        csv.close();
        if (!csv) throw std::runtime_error("Ошибка записи замеров.");
    }
}

int run(int argc, char **argv, Clock::time_point program_start, double mpi_init)
{
    int rank, processes;
    MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank)); MPI(MPI_Comm_size(MPI_COMM_WORLD, &processes));
    Options o = parse(argc, argv);
    if (o.help) { if (!rank) help(argv[0]); return 0; }
    Times times; times.value[MPI_INIT] = mpi_init;
    double begin = MPI_Wtime();
    MPI_Comm local, comm;
    MPI(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local));
    select_gpu(local, rank);
    size_t available, total_memory;
    CUDA(cudaMemGetInfo(&available, &total_memory));
    if (o.memory_fraction) auto_grid(o, processes, available);
    long long unknowns = 1LL * (o.M - 1) * (o.N - 1);
    if ((!o.output.empty() || !o.reference.empty()) && unknowns > INT_MAX)
        throw std::invalid_argument("Для сохранения/сравнения MPI_Gatherv требует не более INT_MAX неизвестных.");
    int dims[2];
    if (!choose_grid(processes, o.M, o.N, dims))
        throw std::invalid_argument("Нет разбиения с отношением сторон доменов от 1/2 до 2.");
    int periods[2] = {0, 0}, coords[2];
    MPI(MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm));
    MPI(MPI_Cart_coords(comm, rank, 2, coords));
    Domain d;
    // dims={ряды по y, столбцы по x}, ряды сверху вниз; x вправо, y вверх.
    d.x = split_axis(o.M, dims[1], coords[1]);
    d.y = split_axis(o.N, dims[0], dims[0] - 1 - coords[0]);
    MPI(MPI_Cart_shift(comm, 1, 1, &d.xm, &d.xp));
    MPI(MPI_Cart_shift(comm, 0, 1, &d.yp, &d.ym));
    Grid g = {};
    g.M = o.M; g.N = o.N; g.nx = d.x.count; g.ny = d.y.count;
    g.first_x = d.x.first; g.first_y = d.y.first; g.stride = size_t(g.ny) + 2;
    g.A1 = -0.1; g.B1 = 1.1; g.A2 = -1.1; g.B2 = 1.1;
    g.h1 = (g.B1 - g.A1) / g.M; g.h2 = (g.B2 - g.A2) / g.N;
    // Те же epsilon и геометрические формулы, что и в main_mpi.cpp/main_forward.cpp.
    g.eps = std::max(g.h1, g.h2) * std::max(g.h1, g.h2);
    g.inv_h1_sq = 1 / (g.h1 * g.h1); g.inv_h2_sq = 1 / (g.h2 * g.h2); g.area = g.h1 * g.h2;
    size_t required = bytes_needed(g.nx, g.ny);
    if (required > available) throw std::runtime_error("Недостаточно GPU-памяти: уменьшите сетку.");
    std::cout << "MPI rank " << rank << ": локальная сетка " << g.nx << 'x' << g.ny
              << ", оценка массивов GPU " << required / (1024.0 * 1024) << " MiB, свободно "
              << available / (1024.0 * 1024) << " MiB из " << total_memory / (1024.0 * 1024) << " MiB\n";
    Solver s(g, d, comm, times); s.init();
    MPI(MPI_Barrier(comm));
    times.value[INITIALIZATION] = MPI_Wtime() - begin;
    double solve_begin = MPI_Wtime(), q1 = -1, loss = std::numeric_limits<double>::infinity();
    long long iterations = 0, limit = o.max_iters ? o.max_iters : unknowns;
    std::string stop;
    for (;;) {
        s.exchange(s.b.w);
        s.kt.start(RESIDUAL);
        residual_q2<<<s.blocks, THREADS>>>(s.b.w, s.b.Q, s.b.B, s.b.z, s.b.partial, g, s.count);
        s.kt.finish(RESIDUAL);
        double q2 = s.sum();
        if (!std::isfinite(q2) || q2 < 0) throw std::runtime_error("Некорректное (r,z).");
        if (q2 == 0) { loss = 0; stop = "нулевое (r,z)"; break; }
        // При достижении защитного лимита по умолчанию сначала проверяем точное
        // решение. Например, у сетки 2x2 всего одна неизвестная и один шаг CG.
        if (iterations >= limit) { stop = "лимит итераций"; break; }
        double beta = q1 < 0 ? 0 : q2 / q1;
        if (!std::isfinite(beta)) throw std::runtime_error("Некорректный beta.");
        s.kt.start(DIRECTION); direction<<<s.blocks, THREADS>>>(s.b.p, s.b.z, beta, g, s.count); s.kt.finish(DIRECTION);
        s.exchange(s.b.p);
        s.kt.start(AP); ap_q3<<<s.blocks, THREADS>>>(s.b.p, s.b.Q, s.b.partial, g, s.count); s.kt.finish(AP);
        double q3 = s.sum();
        if (!std::isfinite(q3) || q3 <= 0) throw std::runtime_error("Некорректное (Ap,p).");
        double alpha = q2 / q3;
        if (!std::isfinite(alpha)) throw std::runtime_error("Некорректный alpha.");
        s.kt.start(UPDATE); update_loss<<<s.blocks, THREADS>>>(s.b.w, s.b.p, alpha, s.b.partial, g, s.count); s.kt.finish(UPDATE);
        double squared = s.sum();
        if (!std::isfinite(squared) || squared < 0) throw std::runtime_error("Некорректная норма изменения решения.");
        loss = std::sqrt(squared); q1 = q2; ++iterations;
        // Критерий CPU: sqrt(h1*h2*SUM((alpha*p)^2)) <= delta, без halo.
        if (!o.benchmark && loss <= o.delta) { stop = "достигнута delta"; break; }
        // Явный лимит используется для одинаковой фиксированной нагрузки:
        // завершаем её без дополнительного вычисления residual_q2.
        if (o.max_iters && iterations >= limit) { stop = "лимит итераций"; break; }
        if (o.max_seconds) {
            double local_seconds = MPI_Wtime() - solve_begin, slowest;
            double start = MPI_Wtime();
            MPI(MPI_Allreduce(&local_seconds, &slowest, 1, MPI_DOUBLE, MPI_MAX, comm));
            times.value[MPI_ALLREDUCE_TIME] += MPI_Wtime() - start;
            if (slowest >= o.max_seconds) { stop = "лимит времени"; break; }
        }
    }
    s.sync();
    times.value[SOLVE] = MPI_Wtime() - solve_begin;
    double diagnostic_begin = MPI_Wtime();
    s.exchange(s.b.w);
    double residual = s.norm(false), rhs = s.norm(true);
    times.value[DIAGNOSTICS] = MPI_Wtime() - diagnostic_begin;
    double solve_max, init_max;
    MPI(MPI_Reduce(&times.value[SOLVE], &solve_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm));
    MPI(MPI_Reduce(&times.value[INITIALIZATION], &init_max, 1, MPI_DOUBLE, MPI_MAX, 0, comm));
    if (!rank) {
        std::cout << std::setprecision(12) << "\nMPI + CUDA\nСетка: M = " << o.M << ", N = " << o.N
          << "\nЧисло процессов/GPU: " << processes
          << "\nРешётка процессов: " << dims[0] << " x " << dims[1] << " (ряды по y x столбцы по x)"
          << "\ndelta: " << o.delta << "\nepsilon: " << g.eps << "\nПотеря: " << loss
          << "\nЧисло итераций: " << iterations << "\nПричина остановки: " << stop
          << "\nКритерий delta выполнен: " << (loss <= o.delta ? "да" : "нет")
          << "\nРежим фиксированной нагрузки: " << (o.benchmark ? "да" : "нет")
          << "\nВремя итераций (max): " << solve_max << " сек."
          << "\nИнициализация (max): " << init_max << " сек."
          << "\n||B-Aw||_E: " << residual << "\nОтносительная невязка: "
          << (rhs > 0 ? residual / rhs : (residual == 0 ? 0 : std::numeric_limits<double>::infinity()))
          << "\nНевязка выводится отдельно и не заменяет критерий остановки.\n";
    }
    output_solution(s, o, dims, rank, processes);
    double cleanup_begin = MPI_Wtime();
    s.sync(); s.b.release(); s.kt.destroy();
    CUDA(cudaDeviceReset());
    MPI(MPI_Comm_free(&comm)); MPI(MPI_Comm_free(&local));
    times.value[CLEANUP] = MPI_Wtime() - cleanup_begin;
    times.value[BEFORE_FINALIZE] = std::chrono::duration<double>(Clock::now() - program_start).count();
    print_timings(times, s.kt, o, rank, processes);
    // Ограниченный запуск допустим для замеров, но не объявляется решённой задачей.
    return 0;
}
} // namespace

int main(int argc, char **argv)
{
    Clock::time_point start = Clock::now();
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    double init_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    int rank = 0, result = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        MPI(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
        result = run(argc, argv, start, init_seconds);
    } catch (const std::exception &e) {
        std::cerr << "MPI rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    Clock::time_point finish_begin = Clock::now();
    int status = MPI_Finalize();
    if (!rank) {
        std::cout << "MPI_Finalize (локально rank 0): "
          << std::chrono::duration<double>(Clock::now() - finish_begin).count() << " сек.\n"
          << "Полное время программы, включая вывод и MPI_Finalize (rank 0): "
          << std::chrono::duration<double>(Clock::now() - start).count() << " сек.\n";
    }
    return status == MPI_SUCCESS ? result : 1;
}
