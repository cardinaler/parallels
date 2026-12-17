#pragma once

#include <chrono>
#include <iomanip>
#include <iostream>

// Монотонные часы доступны в том числе до MPI_Init и после MPI_Finalize.
class WallTimer
{
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();

public:
    void reset() { start = Clock::now(); }
    double seconds() const { return std::chrono::duration<double>(Clock::now() - start).count(); }
};

// Все интервалы измеряются на вызывающем потоке. Время цикла OpenMP
// включает запуск команды нитей, редукцию и неявный барьер в конце цикла.
struct CpuTimings
{
    WallTimer program;
    double setup = 0, initialization = 0, allocation = 0, fields = 0;
    double iterations = 0, residual = 0, direction = 0, ap = 0, update = 0;
    double output = 0, write = 0, cleanup = 0;
#ifdef MPI_VERSION
    double mpi_init = 0, barrier = 0, topology = 0, datatype = 0;
    double halo_w = 0, halo_p = 0, sum_q2 = 0, sum_q3 = 0, sum_loss = 0;
    double time_reduce = 0, pack = 0, gather = 0, unpack = 0;
#ifdef _OPENMP
    double thread_check = 0;
#endif
#endif

    void report() const
    {
        // Суммы сначала вычисляются на каждом процессе. Максимумы отдельных
        // этапов могут принадлежать разным процессам, складывать их нельзя.
        struct Metric { const char *name; double value; };
        const Metric metrics[] = {
#ifdef MPI_VERSION
#ifdef _OPENMP
            {"MPI_Init_thread", mpi_init},
            {"MPI_thread_check_wall", thread_check},
#else
            {"MPI_Init", mpi_init},
#endif
            {"MPI_start_barrier_wall", barrier},
            {"MPI_topology_wall", topology},
            {"MPI_datatype_wall", datatype},
#endif
            {"setup_wall", setup},
            {"initialization_wall", initialization},
            {"allocation_wall", allocation},
            {"init_Q_B", fields},
            {"iterations_wall", iterations},
            {"residual_q2", residual},
            {"direction", direction},
            {"ap_q3", ap},
            {"update_loss", update},
#ifdef MPI_VERSION
            {"MPI_halo_w_wall", halo_w},
            {"MPI_halo_p_wall", halo_p},
            {"MPI_halo_wall", halo_w + halo_p},
            {"MPI_allreduce_q2_wall", sum_q2},
            {"MPI_allreduce_q3_wall", sum_q3},
            {"MPI_allreduce_loss_wall", sum_loss},
            {"MPI_allreduce_wall", sum_q2 + sum_q3 + sum_loss},
            {"MPI_time_reduce_wall", time_reduce},
            {"pack_output", pack},
            {"MPI_gather_wall", gather},
            {"unpack_output", unpack},
#endif
            {"solve_wall", initialization + iterations},
            {"output_wall", output},
            {"write_wall", write},
            {"cleanup_wall", cleanup},
            {"total_before_report_wall", program.seconds()}
        };
        const int n = sizeof(metrics) / sizeof(metrics[0]);
#ifdef MPI_VERSION
        // Только после расчёта и освобождения декартова коммуникатора.
        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        double local[n], low[n], sum[n], high[n];
        for (int i = 0; i < n; ++i)
            local[i] = metrics[i].value;
        MPI_Reduce(local, low, n, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(local, sum, n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(local, high, n, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank != 0)
            return;
        std::cout << "\nПодробные замеры: min / mean / max по MPI-процессам, секунды.\n";
#else
        std::cout << "\nПодробные замеры, секунды.\n";
#endif
        std::cout << std::setprecision(12);
        for (int i = 0; i < n; ++i)
        {
            std::cout << "  " << metrics[i].name << ": ";
#ifdef MPI_VERSION
            std::cout << low[i] << " / " << sum[i] / size << " / " << high[i] << '\n';
#else
            std::cout << metrics[i].value << '\n';
#endif
        }
        std::cout << "solve_wall включает инициализацию всех полей и итерации.\n"
                  << "Времена циклов и обменов накоплены за весь расчёт и входят в этапы.\n";
    }
};
