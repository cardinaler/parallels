#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _OPENMP
#error "Для гибридной программы включите OpenMP: mpicxx -O2 -fopenmp -std=c++11 main_hybrid.cpp -o prog_hybrid"
#endif

using namespace std;

// Сборка: mpicxx -O2 -fopenmp -std=c++11 main_hybrid.cpp -o prog_hybrid
// dims = {число рядов по y, число столбцов по x}.
// coords = {ряд сверху вниз, столбец слева направо}; rank = ряд * dims[1] + столбец.
// Например, dims = {2, 4}: сверху ранги 0, 1, 2, 3; снизу — 4, 5, 6, 7.
double A1 = -0.1, B1 = 1.1, A2 = -1.1, B2 = 1.1;
int M = 400, N = 600;
double h1, h2, eps;
const double delta = 1e-6;

// В w[i][j] индекс i растет вправо по x, индекс j — вверх по y.
// Элементы с фиксированным i лежат подряд: на плоскости это вертикальная линия.
// Индексы 1..nx, 1..ny — собственные неизвестные, крайние слои — halo.
struct Matrix
{
    int ny;
    vector<double> data;

    Matrix(int nx, int ny) : ny(ny), data(size_t(nx + 2) * (ny + 2), 0.0) {}

    double *operator[](int i) { return data.data() + size_t(i) * (ny + 2); }
    const double *operator[](int i) const { return data.data() + size_t(i) * (ny + 2); }
};

struct AxisBlock
{
    int begin, cells; // Геометрический домен: узлы begin..begin+cells включительно.
    int first, count; // Собственные внутренние узлы: first..first+count-1.
};

AxisBlock split_axis(int intervals, int parts, int coord)
{
    // coord отсчитывается в сторону роста физической координаты: вправо или вверх.
    int base = intervals / parts, remainder = intervals % parts;
    AxisBlock block;
    block.begin = coord * base + min(coord, remainder);
    block.cells = base + (coord < remainder ? 1 : 0);
    block.first = max(1, block.begin);
    // Общий узел принадлежит домену со стороны роста координаты (справа или сверху).
    // Внешние границы не являются неизвестными.
    block.count = block.begin + block.cells - block.first;
    return block;
}

bool choose_process_grid(int processes, int dims[2])
{
    double best = numeric_limits<double>::infinity();
    for (int px = 1; px <= processes; ++px)
    {
        if (processes % px != 0)
            continue;
        int py = processes / px;
        if (px >= M || py >= N) // Каждый процесс должен иметь внутренние узлы.
            continue;

        // Делим M и N интервалов, включая общие границы в оба домена.
        // Число узлов домена = число интервалов + 1; размеры отличаются не более чем на 1.
        // Например, 80 x 80 на двух процессах: домены по 81 x 41 узлу.
        // Общие узлы вычисляются одним владельцем и передаются соседу через halo.
        int min_x = M / px + 1, max_x = min_x + (M % px != 0);
        int min_y = N / py + 1, max_y = min_y + (N % py != 0);
        if (2LL * min_x < max_y || max_x > 2LL * min_y)
            continue; // Проверка [1/2, 2] для всех доменов, в том числе крайних.

        double score = abs(log((double(M) / px + 1) / (double(N) / py + 1)));
        if (score < best)
        {
            best = score;
            dims[0] = py; // Число рядов по y.
            dims[1] = px; // Число столбцов по x.
        }
    }
    return isfinite(best);
}

struct Domain
{
    AxisBlock x, y;
    int xm, xp; // Соседи слева и справа (по физической оси x).
    int ym, yp; // Соседи снизу и сверху (по физической оси y).
};

bool I(double x, double y)
{
    return (y * y < x) && (x < 1);
}

// Геометрия и формулы S, Q, B сохранены из main_forward.cpp.
double S(int i, int j)
{
    double xa = A1 + i * h1 - h1 / 2;
    double xb = A1 + i * h1 + h1 / 2;
    double ya = A2 + j * h2 + h2 / 2;
    double yb = A2 + j * h2 - h2 / 2;
    double s = 0.0;

    if (ya <= 0 && yb <= 0) // Симметрия относительно оси абсцисс.
    {
        ya = -ya;
        yb = -yb;
        swap(ya, yb);
    }

    bool t1 = I(xa, ya), t2 = I(xb, ya), t3 = I(xa, yb), t4 = I(xb, yb);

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

double phi(double x, double y)
{
    return sin(x + y);
}

double A(const Matrix &w, const Matrix &Q, int i, int j)
{
    double p1 = -(w[i + 1][j] - 2 * w[i][j] + w[i - 1][j]) / (h1 * h1) - (w[i][j + 1] - 2 * w[i][j] + w[i][j - 1]) / (h2 * h2);
    double p2 = Q[i][j] * w[i][j];
    return p1 + p2;
}

void init_Q_B(Matrix &Q, Matrix &B, const Domain &d)
{
#pragma omp parallel for schedule(static)
    for (int i = 1; i <= d.x.count; ++i)
    {
        int gi = d.x.first + i - 1;
        double x_i = A1 + gi * h1;
        for (int j = 1; j <= d.y.count; ++j)
        {
            int gj = d.y.first + j - 1;
            double y_j = A2 + gj * h2;
            Q[i][j] = (1 / (h1 * h2)) * (h1 * h2 - S(gi, gj)) / (eps * eps);
            B[i][j] = 1 + Q[i][j] * phi(x_i, y_j);

            // Условия на внешней границе перенесены в B, как в последовательном коде.
            // Поэтому внешние halo w и p остаются нулевыми, а не равными phi.
            if (gi == 1)
                B[i][j] += phi(A1, y_j) / (h1 * h1);
            if (gj == 1)
                B[i][j] += phi(x_i, A2) / (h2 * h2);
            if (gi == M - 1)
                B[i][j] += phi(B1, y_j) / (h1 * h1);
            if (gj == N - 1)
                B[i][j] += phi(x_i, B2) / (h2 * h2);
        }
    }
}

void exchange(Matrix &w, const Domain &d, MPI_Datatype column, MPI_Comm comm)
{
    int nx = d.x.count, ny = d.y.count;
    MPI_Sendrecv(&w[1][1], ny, MPI_DOUBLE, d.xm, 0,
                 &w[nx + 1][1], ny, MPI_DOUBLE, d.xp, 0, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&w[nx][1], ny, MPI_DOUBLE, d.xp, 1,
                 &w[0][1], ny, MPI_DOUBLE, d.xm, 1, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&w[1][1], 1, column, d.ym, 2,
                 &w[1][ny + 1], 1, column, d.yp, 2, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&w[1][ny], 1, column, d.yp, 3,
                 &w[1][0], 1, column, d.ym, 3, comm, MPI_STATUS_IGNORE);
}

double global_sum(double local, MPI_Comm comm)
{
    double result;
    MPI_Allreduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, comm);
    return result;
}

void save_res(const Matrix &w, const Domain &d, const int dims[2],
              MPI_Comm comm, const string &filename)
{
    int rank, processes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);
    vector<double> local(size_t(d.x.count) * d.y.count);
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= d.x.count; ++i)
        for (int j = 1; j <= d.y.count; ++j)
            local[size_t(i - 1) * d.y.count + j - 1] = w[i][j];

    vector<int> counts, offsets;
    vector<double> packed;
    if (rank == 0)
    {
        counts.resize(processes);
        offsets.resize(processes);
        int offset = 0;
        for (int r = 0; r < processes; ++r)
        {
            int coords[2];
            MPI_Cart_coords(comm, r, 2, coords);
            AxisBlock x = split_axis(M, dims[1], coords[1]);
            AxisBlock y = split_axis(N, dims[0], dims[0] - 1 - coords[0]);
            counts[r] = x.count * y.count;
            offsets[r] = offset;
            offset += counts[r];
        }
        packed.resize(offset);
    }

    MPI_Gatherv(local.data(), int(local.size()), MPI_DOUBLE, packed.data(),
                counts.data(), offsets.data(), MPI_DOUBLE, 0, comm);

    if (rank == 0)
    {
        vector<double> full(size_t(M - 1) * (N - 1));
        for (int r = 0; r < processes; ++r)
        {
            int coords[2];
            MPI_Cart_coords(comm, r, 2, coords);
            AxisBlock x = split_axis(M, dims[1], coords[1]);
            AxisBlock y = split_axis(N, dims[0], dims[0] - 1 - coords[0]);
            for (int i = 0; i < x.count; ++i)
                for (int j = 0; j < y.count; ++j)
                    full[size_t(x.first + i - 1) * (N - 1) + y.first + j - 1] = packed[size_t(offsets[r]) + size_t(i) * y.count + j];
        }

        ofstream out(filename);
        if (!out)
            throw runtime_error("Не удалось открыть файл результата: " + filename);
        // Формат как в main_forward.cpp: (M-1) строк по (N-1) значений.
        out << setprecision(17);
        for (int i = 0; i < M - 1; ++i)
        {
            for (int j = 0; j < N - 1; ++j)
                out << full[size_t(i) * (N - 1) + j] << ' ';
            out << '\n';
        }
        out.close();
        if (!out)
            throw runtime_error("Ошибка записи результата: " + filename);
        cout << "Результат сохранен: " << filename << '\n';
    }
}

int parse_grid_size(const string &text)
{
    size_t used = 0;
    int value = stoi(text, &used);
    if (used != text.size() || value < 2 || value > numeric_limits<int>::max() - 2)
        throw invalid_argument("M и N должны быть целыми числами не меньше 2.");
    return value;
}

int run(int argc, char *argv[])
{
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if ((argc == 2 && string(argv[1]) == "--help") || (argc != 1 && argc != 3 && argc != 4))
    {
        if (rank == 0)
            cout << "Запуск: OMP_NUM_THREADS=T mpiexec -np P " << argv[0]
                 << " [M N [файл_результата]]\n"
                 << "По умолчанию: M=400, N=600, T=4 (если OMP_NUM_THREADS не задано).\n"
                 << "Пункт 7: M=N=80, P=1 или 2, T=4 на каждый MPI-процесс.\n";
        return argc == 2 && string(argv[1]) == "--help" ? 0 : 1;
    }
    if (argc >= 3)
    {
        M = parse_grid_size(argv[1]);
        N = parse_grid_size(argv[2]);
    }
    // MPI_Gatherv использует счетчики и смещения типа int.
    if (1LL * (M - 1) * (N - 1) > numeric_limits<int>::max())
        throw invalid_argument("Сетка слишком большая для счетчиков MPI_Gatherv.");
    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    eps = max(h1, h2) * max(h1, h2);

    int dims[2];
    if (!choose_process_grid(processes, dims))
        throw invalid_argument("Для этой сетки и числа процессов нет прямоугольного разбиения "
                               "с отношением числа узлов от 1/2 до 2. Измените M, N или число процессов.");

    // Учитываем OMP_NUM_THREADS, запрещаем динамическое уменьшение команды нитей.
    if (getenv("OMP_NUM_THREADS") == nullptr)
        omp_set_num_threads(4);
    omp_set_dynamic(0);

    // Измеряем реальный размер команды, а не только запрошенное число нитей.
    int thread_count = 0;
#pragma omp parallel
    {
#pragma omp single
        thread_count = omp_get_num_threads();
    }
    int min_threads, max_threads;
    MPI_Allreduce(&thread_count, &min_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&thread_count, &max_threads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (min_threads != max_threads)
        throw runtime_error("Число OpenMP-нитей различается между MPI-процессами. "
                            "Задайте одинаковое OMP_NUM_THREADS на всех процессах.");

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();
    MPI_Comm comm;
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm);
    MPI_Comm_rank(comm, &rank);
    int coords[2];
    MPI_Cart_coords(comm, rank, 2, coords);
    Domain d;
    // Столбцы идут слева направо, как x; ряды идут сверху вниз, против роста y.
    d.x = split_axis(M, dims[1], coords[1]);
    d.y = split_axis(N, dims[0], dims[0] - 1 - coords[0]);
    MPI_Cart_shift(comm, 1, 1, &d.xm, &d.xp); // Столбец - 1: слева, + 1: справа.
    MPI_Cart_shift(comm, 0, 1, &d.yp, &d.ym); // Ряд - 1: сверху, + 1: снизу.
    int nx = d.x.count, ny = d.y.count;
    Matrix Q(nx, ny), B(nx, ny), w(nx, ny), p(nx, ny);
    init_Q_B(Q, B, d);

    MPI_Datatype column;
    // column — столбец в памяти, но горизонтальная граница на плоскости: j фиксирован.
    MPI_Type_vector(nx, 1, ny + 2, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);

    double q1 = -1.0;
    double loss = 100;
    int cnt = 0;
    const int max_iterations = (M - 1) * (N - 1);
    while (loss > delta)
    {
        if (cnt >= max_iterations)
            throw runtime_error("Критерий остановки не достигнут за число итераций, равное числу неизвестных.");
        exchange(w, d, column, comm);
        double q2_local = 0.0;
        // Сначала суммируем по нитям процесса, затем global_sum — по процессам.
#pragma omp parallel for collapse(2) reduction(+ : q2_local) schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
            {
                double r = B[i][j] - A(w, Q, i, j);
                double z = r / (2 / (h1 * h1) + 2 / (h2 * h2) + Q[i][j]);
                q2_local += h1 * h2 * r * z;
            }
        double q2 = global_sum(q2_local, comm);
        if (!isfinite(q2) || q2 < 0)
            throw runtime_error("Некорректное скалярное произведение (z, r).");
        if (q2 == 0) // Точное решение: не допускаем деления 0/0.
        {
            loss = 0;
            break;
        }
        double beta = q1 < 0 ? 0.0 : q2 / q1;
#pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
            {
                double r = B[i][j] - A(w, Q, i, j);
                double z = r / (2 / (h1 * h1) + 2 / (h2 * h2) + Q[i][j]);
                p[i][j] = z + beta * p[i][j];
            }

        // parallel for завершён: все значения p готовы перед передачей соседям.
        exchange(p, d, column, comm);
        double q3_local = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : q3_local) schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
                q3_local += h1 * h2 * A(p, Q, i, j) * p[i][j];
        double q3 = global_sum(q3_local, comm);
        if (!isfinite(q3) || q3 <= 0)
            throw runtime_error("Некорректное скалярное произведение (Ap, p).");
        double alpha = q2 / q3;
        if (!isfinite(alpha))
            throw runtime_error("Некорректный шаг alpha.");

        double loss_local = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : loss_local) schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
            {
                w[i][j] = w[i][j] + alpha * p[i][j];
                loss_local += h1 * h2 * (alpha * p[i][j]) * (alpha * p[i][j]);
            }
        // Критерий из main_forward.cpp: ||w^(k+1) - w^k||_E <= delta.
        // В глобальную норму входят только собственные узлы, без halo.
        loss = sqrt(global_sum(loss_local, comm));
        if (!isfinite(loss))
            throw runtime_error("Норма изменения решения не является конечным числом.");
        q1 = q2;
        ++cnt;
    }

    double local_time = MPI_Wtime() - start_time, elapsed;
    MPI_Reduce(&local_time, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (rank == 0)
    {
        cout << setprecision(10);
        cout << "Гибридное вычисление (MPI + OpenMP)\n";
        cout << "Сетка: M = " << M << ", N = " << N << '\n';
        cout << "Число процессов: " << processes << '\n';
        cout << "Число OpenMP-нитей на процесс: " << thread_count << '\n';
        cout << "Всего вычислительных нитей: " << 1LL * processes * thread_count << '\n';
        cout << "Решетка процессов: " << dims[0] << " x " << dims[1]
             << " (ряды по y x столбцы по x)\n";
        cout << "delta: " << delta << '\n';
        cout << "Потеря: " << loss << '\n';
        cout << "Время выполнения: " << elapsed << " сек.\n";
        cout << "Число итераций: " << cnt << '\n';
    }
    // Сборка полного решения нужна только при сохранении и не входит в замер времени.
    if (argc == 4)
        save_res(w, d, dims, comm, argv[3]);
    MPI_Type_free(&column);
    MPI_Comm_free(&comm);
    return 0;
}

int main(int argc, char *argv[])
{
    // FUNNELED: только поток, вызвавший MPI_Init_thread, обращается к MPI.
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
    {
        cerr << "Не удалось инициализировать MPI с поддержкой потоков.\n";
        return 1;
    }
    int result = 0;
    try
    {
        if (provided < MPI_THREAD_FUNNELED)
            throw runtime_error("MPI не предоставляет требуемый уровень MPI_THREAD_FUNNELED.");
        result = run(argc, argv);
    }
    catch (const exception &e)
    {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        cerr << "Процесс " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return result;
}
