#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <cmath>
#include <vector>
#include <fstream>
#include <iomanip>
#include <string>
#include <omp.h>

#include "cpu_timings.hpp"

using namespace std;

double A1 = -0.1, B1 = 1.1, A2 = -1.1, B2 = 1.1;
int M = 400, N = 600;
double h1, h2, eps;
const double delta = 1e-6;
vector<vector<double>> Q, B;

bool I(double x, double y) // Принадлежит ли точка области (индикатор по сути)
{
    return (y * y < x) && (x < 1);
}

double S(int i, int j) // Площадь пересечения прямоугольника с исходной областью
{
    double xa = A1 + i * h1 - h1 / 2;
    double xb = A1 + i * h1 + h1 / 2;
    double ya = A2 + j * h2 + h2 / 2;
    double yb = A2 + j * h2 - h2 / 2;
    double s = 0.0;

    if (ya <= 0 && yb <= 0) // Так как область симметрична относительно оси абсцисс
    {
        ya = -ya;
        yb = -yb;
        swap(ya, yb);
    }

    bool t1 = I(xa, ya), t2 = I(xb, ya), t3 = I(xa, yb), t4 = I(xb, yb);

    if (!t1 && !t2 && !t3 && t4)
    {
        s = (xb - yb * yb) * (sqrt(xb) - yb) / 2;
    }
    else if (!t1 && t2 && !t3 && t4)
    {
        s = (xb - yb * yb + xb - ya * ya) * (ya - yb) / 2;
    }
    else if (!t1 && t2 && t3 && t4)
    {
        s = (xb - xa) * (ya - yb) - (ya - sqrt(xa)) * (ya * ya - xa) / 2;
    }
    else if (!t1 && !t2 && t3 && t4)
    {
        s = (sqrt(xa) - yb + sqrt(xb) - yb) * (xb - xa) / 2;
    }
    else if (!t1 && !t2 && t3 && !t4)
    {
        s = (sqrt(xa) - yb + 1 - yb) * (1 - xa) / 2;
    }
    else if (t1 && !t2 && t3 && !t4)
    {
        s = (1 - xa) * (ya - yb);
    }
    else if (t1 && t2 && t3 && t4)
    {
        s = (xb - xa) * (ya - yb);
    }

    return s;
}

double phi(double x, double y)
{
    return sin(x + y);
}

double A(const vector<vector<double>> &w, int i, int j)
{
    double p1 = -(w[i + 1][j] - 2 * w[i][j] + w[i - 1][j]) / (h1 * h1) - (w[i][j + 1] - 2 * w[i][j] + w[i][j - 1]) / (h2 * h2);

    double p2 = Q[i][j] * w[i][j];

    return p1 + p2;
}

void init_Q_B() // Заполняет матрицы Q и B
{
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < M; ++i)
    {
        for (int j = 1; j < N; ++j)
        {
            double x_i = A1 + i * h1;
            double y_j = A2 + j * h2;

            Q[i][j] = (1 / (h1 * h2)) * (h1 * h2 - S(i, j)) / (eps * eps);

            B[i][j] = 1 + Q[i][j] * phi(x_i, y_j);

            if (i == 1)
            {
                B[i][j] += phi(A1, y_j) / (h1 * h1);
            }
            if (j == 1)
            {
                B[i][j] += phi(x_i, A2) / (h2 * h2);
            }
            if (i == M - 1)
            {
                B[i][j] += phi(B1, y_j) / (h1 * h1);
            }
            if (j == N - 1)
            {
                B[i][j] += phi(x_i, B2) / (h2 * h2);
            }
        }
    }
}

void save_res(const vector<vector<double>> &w, const string &filename)
{
    ofstream out(filename);
    if (!out)
        throw runtime_error("Не удалось открыть файл результата: " + filename);

    // Внутренние узлы, как в MPI: строка соответствует x_i, столбец — y_j.
    out << setprecision(numeric_limits<double>::max_digits10);
    for (int i = 1; i < M; ++i)
    {
        for (int j = 1; j < N; ++j)
        {
            if (j != 1)
                out << ' ';
            out << w[i][j];
        }
        out << '\n';
    }
    out.close();
    if (!out)
        throw runtime_error("Ошибка записи результата: " + filename);
}

int parse_int(const string &text, const string &name, int minimum)
{
    size_t used = 0;
    long long value = 0;
    try
    {
        value = stoll(text, &used);
    }
    catch (const exception &)
    {
        throw invalid_argument("Некорректное значение " + name + ": " + text);
    }
    if (used != text.size() || value < minimum || value > numeric_limits<int>::max() - 2)
        throw invalid_argument(name + " должно быть целым числом от " + to_string(minimum)
                               + " до " + to_string(numeric_limits<int>::max() - 2) + ".");
    return static_cast<int>(value);
}

int main(int argc, char *argv[])
try
{
    CpuTimings times;
    const bool help = argc == 2 && string(argv[1]) == "--help";
    if (help || (argc != 1 && argc != 2 && argc != 4 && argc != 5 && argc != 6))
    {
        cout << "Запуск: " << argv[0] << " [T [M N [файл_результата [K]]]]\n"
             << "По умолчанию M=400, N=600. Без имени файла решение не сохраняется.\n"
             << "K — число итераций. Без K расчёт идёт до достижения delta.\n"
             << "Для K итераций без сохранения укажите - вместо имени файла.\n";
        return help ? 0 : 1;
    }
    int thread_count = argc >= 2 ? parse_int(argv[1], "T", 1) : omp_get_max_threads();
    omp_set_dynamic(0);
    omp_set_num_threads(thread_count);

    if (argc >= 4)
    {
        M = parse_int(argv[2], "M", 2);
        N = parse_int(argv[3], "N", 2);
    }
    if (1LL * (M - 1) * (N - 1) > numeric_limits<int>::max())
        throw invalid_argument("Слишком много внутренних узлов для счётчика итераций.");

    const int fixed_iterations = argc == 6 ? parse_int(argv[5], "K", 1) : 0;
    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    eps = max(h1, h2) * max(h1, h2);
    times.setup = times.program.seconds();
    WallTimer solve, phase;
    Q.assign(M + 1, vector<double>(N + 1));
    B.assign(M + 1, vector<double>(N + 1));

    double start_time = omp_get_wtime();

    vector<vector<double>> w(M + 1, vector<double>(N + 1, 0.0));
    vector<vector<double>> p(M + 1, vector<double>(N + 1, 0.0));

    times.allocation = phase.seconds();
    phase.reset();
    init_Q_B();
    times.fields = phase.seconds();

    double beta;
    double q1 = -1.0; // (z_{k - 1}, r_{k - 1})
    double q2;        // (z_k, r_k)
    double q3;        // (Ap, p)
    double alpha;
    double loss = 100;

    int cnt = 0;
    times.initialization = solve.seconds();
    WallTimer steps;
    while (fixed_iterations > 0 ? cnt < fixed_iterations : loss > delta)
    {
        q2 = 0.0;

        phase.reset();
#pragma omp parallel for collapse(2) reduction(+ : q2) schedule(static)
        for (int i = 1; i < M; ++i)
        {
            for (int j = 1; j < N; ++j)
            {
                double r = B[i][j] - A(w, i, j);
                double z = r / (2 / (h1 * h1) + 2 / (h2 * h2) + Q[i][j]);
                q2 += h1 * h2 * r * z;
            }
        }
        times.residual += phase.seconds();

        // При точном решении следующий шаг дал бы деление 0/0.
        if (q2 == 0.0)
        {
            loss = 0.0;
            break;
        }
        if (q1 < 0)
        {
            beta = 0.0;
        }
        else
        {
            beta = q2 / q1;
        }

        phase.reset();
#pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i < M; ++i)
        {
            for (int j = 1; j < N; ++j)
            {
                double r = B[i][j] - A(w, i, j);
                double z = r / (2 / (h1 * h1) + 2 / (h2 * h2) + Q[i][j]);
                p[i][j] = z + beta * p[i][j];
            }
        }
        times.direction += phase.seconds();

        q3 = 0.0;

        phase.reset();
#pragma omp parallel for collapse(2) reduction(+ : q3) schedule(static)
        for (int i = 1; i < M; ++i)
        {
            for (int j = 1; j < N; ++j)
            {
                q3 += h1 * h2 * A(p, i, j) * p[i][j];
            }
        }
        times.ap += phase.seconds();

        alpha = q2 / q3;
        loss = 0.0;

        phase.reset();
#pragma omp parallel for collapse(2) reduction(+ : loss) schedule(static)
        for (int i = 1; i < M; ++i)
        {
            for (int j = 1; j < N; ++j)
            {
                w[i][j] = w[i][j] + alpha * p[i][j];
                loss += h1 * h2 * (alpha * p[i][j]) * (alpha * p[i][j]);
            }
        }
        times.update += phase.seconds();
        loss = sqrt(loss);
        if (!isfinite(loss))
            throw runtime_error("Некорректная норма изменения решения.");
        ++cnt;

        q1 = q2;
    }

    double elapsed_time = omp_get_wtime() - start_time;

    times.iterations = steps.seconds();

    cout << "Параллельное вычисление" << endl;
    cout << setprecision(12);
    cout << "Сетка: M = " << M << ", N = " << N << endl;
    cout << "Число потоков: " << thread_count << endl;
    cout << "Потеря: " << loss << endl;
    cout << "Время выполнения: " << elapsed_time << " сек." << endl;
    cout << "Число итераций: " << cnt << endl;

    if (argc == 5 || (argc == 6 && string(argv[4]) != "-"))
    {
        phase.reset();
        save_res(w, argv[4]);
        times.write = phase.seconds();
        cout << "Результат сохранен: " << argv[4] << '\n';
        times.output = phase.seconds();
    }

    phase.reset();
    for (auto *field : {&Q, &B, &w, &p})
        vector<vector<double>>().swap(*field);
    times.cleanup = phase.seconds();
    times.report();
    cout << "Полное время программы, включая вывод: " << times.program.seconds() << " сек.\n";
    return 0;
}
catch (const exception &e)
{
    cerr << e.what() << '\n';
    return 1;
}
