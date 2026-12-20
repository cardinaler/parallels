# Сборка и запуск на IBM Polus

Задача Дирихле для уравнения Пуассона, вариант 11.

[Последовательная программа](#forward) · [OpenMP](#openmp) · [MPI](#mpi) · [MPI + OpenMP](#hybrid) · [MPI + CUDA](#cuda) · [Сравнение решений](#compare)

Все команды выполняются в Bash из корня распакованной папки `submission/`.
Каждый пример запуска соответствует **одной конфигурации и одному расчёту**.
Смена каталога в круглых скобках действует только внутри блока.

- `M` и `N` — число интервалов сетки по x и y.
- `P` — число MPI-процессов, `T` — число нитей OpenMP на процесс.
- Для проверки корректности используется сетка 400 × 600 и точность δ = 10⁻⁶.
  Один раз сохраните [последовательное решение](#reference) для сравнения.
- На сетке 15280 × 22920 измеряется время **10 итераций** без записи решения.
  В программах CPU этим параметрам соответствуют аргументы `- 10`.

После отправки задания через `bsub` или `mpisubmit.pl` дождитесь его завершения.
Журналы `.out` и `.err` находятся в каталоге отправки.

<a id="forward"></a>
## 1. Последовательная программа

[Отчёт по последовательной программе](reports/01_Sequential.pdf)

### Сборка

```bash
(cd src && g++ -O2 -std=c++11 main_forward.cpp -o prog)
```

### Запуск для выбранных M и N

Без аргументов программа решает задачу на сетке 400 × 600.

```bash
(cd src && ./prog)
```

Для другой сетки задайте размеры явно. В примере выбрана сетка 80 × 80.

```bash
M=80
N=80
(cd src && ./prog "$M" "$N")
```

<a id="reference"></a>
### Проверка сходимости и сохранение эталона

Сверьте строку `Число итераций` с таблицей. В строке `Потеря` выводится
норма последней поправки. В расчётах до заданной точности она не превышает 10⁻⁶.

| Сетка | 20 × 20 | 40 × 40 | 80 × 80 | 400 × 600 | 800 × 1200 |
|---|---:|---:|---:|---:|---:|
| Итерации в отчёте | 44 | 86 | 158 | 819 | 1565 |

Для поузловой проверки параллельных версий сохраните решение в `result/check/res_forward.txt`.

```bash
mkdir -p result/check
(cd src && ./prog 400 600 ../result/check/res_forward.txt)
```

### Замер на сетке 15280 × 22920

Последовательный расчёт выполняется на одном ядре. Время инициализации
и итераций вместе выводится в строке `solve_wall` файла `forward_k10.<JOBID>.out`.

```bash
mkdir -p build_cuda result/cpu_timings
g++ -O2 -std=c++11 src_cuda/main_forward.cpp -o build_cuda/prog_forward
(
    cd result/cpu_timings
    bsub -J forward_k10 -n 1 -W 00:15 -R "span[hosts=1] affinity[core(1)]" \
        -o "forward_k10.%J.out" -e "forward_k10.%J.err" \
        ../../build_cuda/prog_forward 15280 22920 - 10
)
```

<a id="openmp"></a>
## 2. OpenMP

[Отчёт по OpenMP](reports/02_OpenMP.pdf)

### Сборка

```bash
(cd src && g++ -O2 -fopenmp -std=c++11 main_openmp.cpp -o prog_openmp)
```

### Запуск для выбранных T, M и N

| Сетка M × N | Число нитей T в отчёте |
|---|---|
| 80 × 80 | 1, 4, 16 |
| 400 × 600 | 2, 4, 8, 16 |
| 800 × 1200 | 4, 8, 16, 32 |

В примере один процесс использует 8 нитей. Значение `T` передаётся
планировщику через `-t` и программе первым аргументом после `--`.

```bash
T=8
M=400
N=600
(cd src && mpisubmit.pl -p 1 -t "$T" ./prog_openmp -- "$T" "$M" "$N")
```

### Проверка корректности

Для проверки из отчёта сохраните решение на 16 нитях.

```bash
mkdir -p result/check
(cd src && mpisubmit.pl -p 1 -t 16 ./prog_openmp -- 16 400 600 ../result/check/res_openmp.txt)
```

После завершения задания [сравните решение с эталоном](#compare).

```bash
python3 compare.py result/check/res_forward.txt result/check/res_openmp.txt --grid 400 600
```

В отчёте получено 819 итераций, максимальное отклонение равно **1,265654 × 10⁻¹⁴**.

### Замер на сетке 15280 × 22920

В LSF-файле заданы 20 нитей. Время расчёта указано в строке `solve_wall`.

```bash
mkdir -p build_cuda result/cpu_timings
g++ -O2 -std=c++11 -fopenmp src_cuda/main_openmp.cpp -o build_cuda/prog_openmp
(cd result/cpu_timings && bsub < ../../scripts_cuda/OpenMP_large.lsf)
```

<a id="mpi"></a>
## 3. MPI

[Отчёт по MPI](reports/03_MPI.pdf)

### Сборка

```bash
source /polusfs/setenv/setup.SMPI
(cd src && mpicxx -O2 -std=c++11 main_mpi.cpp -o prog_mpi)
```

### Запуск для выбранных P, M и N

| Сетка M × N | Число процессов P в отчёте |
|---|---|
| 80 × 80 | 1, 2, 4 |
| 400 × 600 | 2, 4, 8, 16 |
| 800 × 1200 | 4, 8, 16, 32 |

Пример для 8 процессов на одном узле. Параметр `-n` задаёт число процессов.
Скрипт `src/MPI_job.lsf` получает его из `LSB_DJOB_NUMPROC` и передаёт
в `mpiexec -np`. Размеры сетки передаются через `GRID_M` и `GRID_N`.

```bash
P=8
M=400
N=600
(
    cd src
    GRID_M="$M" GRID_N="$N" bsub -n "$P" -R "span[hosts=1]" < MPI_job.lsf
)
```

Для **32 процессов** на сетке 800 × 1200 требуется размещение по 16 процессов
на каждом из двух узлов. Для этой конфигурации используйте отдельную команду.

```bash
(cd src && GRID_M=800 GRID_N=1200 bsub -n 32 -R "span[ptile=16]" < MPI_job.lsf)
```

### Проверка корректности

Скрипт `MPI_check.lsf` запускает 16 процессов на сетке 400 × 600.
Процесс с рангом 0 собирает блоки и сохраняет решение.

```bash
mkdir -p result/check
(cd result/check && bsub < ../../scripts/MPI_check.lsf)
```

После завершения задания [сравните решение с эталоном](#compare).

```bash
python3 compare.py result/check/res_forward.txt result/check/res_mpi.txt --grid 400 600
```

В отчёте получено 819 итераций, максимальное отклонение равно **1,432188 × 10⁻¹⁴**.

### Замер на сетке 15280 × 22920

В LSF-файле заданы 20 процессов. Для времени расчёта используется
последнее значение строки `solve_wall` — максимум по процессам.

```bash
source /polusfs/setenv/setup.SMPI
mkdir -p build_cuda result/cpu_timings
mpicxx -O2 -std=c++11 src_cuda/main_mpi.cpp -o build_cuda/prog_mpi
(cd result/cpu_timings && bsub < ../../scripts_cuda/MPI_large.lsf)
```

<a id="hybrid"></a>
## 4. MPI + OpenMP

[Отчёт по гибридной программе](reports/04_MPI_OpenMP.pdf)

### Сборка

```bash
source /polusfs/setenv/setup.SMPI
mkdir -p build result/hybrid
(cd src && mpicxx -O2 -fopenmp -std=c++11 main_hybrid.cpp -o ../build/prog_hybrid)
```

### Запуск для выбранных P, T, M и N

| Сетка M × N | Процессы P | Нити на процесс T |
|---|---:|---|
| 400 × 600 | 2 | 1, 2, 4, 8 |
| 800 × 1200 | 4 | 1, 2, 4, 8 |

В примере два MPI-процесса используют по четыре нити. Параметр `-n`
задаёт число процессов, `affinity[core(...)]` — число ядер на процесс.
Скрипт устанавливает `OMP_NUM_THREADS` равным `HYBRID_THREADS`.

```bash
P=2
T=4
M=400
N=600
(
    cd result/hybrid
    GRID_M="$M" GRID_N="$N" HYBRID_THREADS="$T" \
        bsub -n "$P" -R "span[hosts=1] affinity[core($T)]" < ../../scripts/Hybrid_job.lsf
)
```

Для **4 процессов по 8 нитей** на сетке 800 × 1200 используются два узла
по два процесса. Для этой конфигурации выполните следующий блок.

```bash
(
    cd result/hybrid
    GRID_M=800 GRID_N=1200 HYBRID_THREADS=8 \
        bsub -n 4 -R "span[ptile=2] affinity[core(8)]" < ../../scripts/Hybrid_job.lsf
)
```

### Проверка корректности

Скрипт `Hybrid_check.lsf` запускает два процесса по восемь нитей на сетке 400 × 600.

```bash
mkdir -p result/check
(cd result/check && bsub < ../../scripts/Hybrid_check.lsf)
```

После завершения задания [сравните решение с эталоном](#compare).

```bash
python3 compare.py result/check/res_forward.txt result/check/res_hybrid.txt --grid 400 600
```

В отчёте получено 819 итераций, максимальное отклонение равно **1,676437 × 10⁻¹⁴**.

### Замер на сетке 15280 × 22920

В LSF-файле заданы 20 процессов по 8 нитей на одном узле.
Время расчёта — последнее значение строки `solve_wall`.

```bash
source /polusfs/setenv/setup.SMPI
mkdir -p build_cuda result/cpu_timings
mpicxx -O2 -std=c++11 -fopenmp src_cuda/main_hybrid.cpp -o build_cuda/prog_hybrid
(cd result/cpu_timings && bsub < ../../scripts_cuda/Hybrid_friend.lsf)
```

<a id="cuda"></a>
## 5. MPI + CUDA

[Сводный отчёт с результатами MPI + CUDA](reports/05_MPI_CUDA.pdf)

### Сборка

Для обеих сеток используется один исполняемый файл `build/prog_mpi_cuda`.
В Makefile параметр `ARCH=sm_60` соответствует Tesla P100.

```bash
source /polusfs/setenv/setup.SMPI
mkdir -p build result/mpi_cuda
(cd src && make ARCH=sm_60 HOST_COMP=mpicc)
```

### Запуск на сетке 400 × 600

Число MPI-процессов равно числу GPU. Выберите одну команду.
Оба скрипта сохраняют решение и подробные замеры времени.

**P = 1, одна GPU**

```bash
(cd result/mpi_cuda && bsub < ../../scripts/MPI_CUDA_1gpu.lsf)
```

**P = 2, две GPU**

```bash
(cd result/mpi_cuda && bsub < ../../scripts/MPI_CUDA_2gpu.lsf)
```

### Проверка корректности

После завершения выбранного задания [сравните с эталоном](#compare)
соответствующий файл решения. Для одной GPU выполните

```bash
python3 compare.py result/check/res_forward.txt result/mpi_cuda/res_gpu1.txt --grid 400 600
```

Для двух GPU выполните

```bash
python3 compare.py result/check/res_forward.txt result/mpi_cuda/res_gpu2.txt --grid 400 600
```

Обе конфигурации в отчёте выполнили 819 итераций.

| GPU | Решение | Замеры | Максимальное отклонение |
|---:|---|---|---:|
| 1 | `result/mpi_cuda/res_gpu1.txt` | `times_gpu1.csv` | 1,076916 × 10⁻¹⁴ |
| 2 | `result/mpi_cuda/res_gpu2.txt` | `times_gpu2.csv` | 1,143530 × 10⁻¹⁴ |

### Замер на сетке 15280 × 22920

Выберите одну команду. Скрипт передаёт программе параметры
`15280 22920 --benchmark --max-iters 10`.

**P = 1, одна GPU**

```bash
(cd result/mpi_cuda && bsub < ../../scripts/MPI_CUDA_large_1gpu.lsf)
```

**P = 2, две GPU**

```bash
(cd result/mpi_cuda && bsub < ../../scripts/MPI_CUDA_large_2gpu.lsf)
```

В `result/mpi_cuda/` появится файл `times_gpu1_large_k10.<JOBID>.csv`
или `times_gpu2_large_k10.<JOBID>.csv`. Время расчёта в отчёте равно сумме
значений столбца `max` для строк `initialization_wall` и `iterations_wall`.

<a id="compare"></a>
## Сравнение решений по максимум-норме

Скрипт [compare.py](compare.py) вычисляет наибольшую абсолютную разность
значений в соответствующих узлах двух матриц. Достаточно Python 3 со стандартной
библиотекой. Первым аргументом передайте путь к [эталону](#reference),
вторым — к проверяемому решению. Оба файла могут называться `res.txt`,
если они находятся в разных каталогах.

```bash
python3 compare.py forward/res.txt mpi/res.txt
```

Замените пути в примере на свои. Файлы должны содержать прямоугольные
матрицы чисел без заголовков. Каждая строка соответствует одному значению
индекса i, столбец — индексу j. Числа разделяются пробелами или табуляцией.

По умолчанию скрипт определяет размеры по файлам. Параметр `--grid M N`
дополнительно проверяет, что в каждом файле записаны все внутренние узлы.
Для `--grid 400 600` это 399 строк по 599 чисел. Пустые файлы,
разные размеры, нечисловые значения, NaN и бесконечности вызывают ошибку.

Пример вывода для MPI на 16 процессах из отчёта

```text
Максимум-норма разности = 1.432188e-14
```

Нулевое значение означает совпадение во всех узлах. При параллельном
суммировании последние цифры могут меняться из-за порядка операций.
