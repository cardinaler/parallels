# Сборка на Полюсе из корня проекта:
#   make -C src ARCH=sm_60 HOST_COMP=mpicc
# Для GPU с compute capability 3.5: ARCH=sm_35 (нужен поддерживающий её CUDA Toolkit).
# Каталог для TARGET должен существовать. Для сборки в src задайте TARGET=prog_mpi_cuda.
# Проверка компилятора Spectrum MPI: OMPI_CC=gcc mpicc --showme:command

NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
MPI_CC ?= gcc
TARGET ?= ../build/prog_mpi_cuda
NVCCFLAGS ?= -O2

SOURCE := main_mpi_cuda.cu
HEADERS := main_mpi_cuda_kernels.cuh

ifneq ($(ARCH),sm_35)
ifneq ($(ARCH),sm_60)
$(error ARCH должен быть sm_35 или sm_60)
endif
endif

.DEFAULT_GOAL := all
.PHONY: all cuda FORCE

all cuda: $(TARGET)

# Единственный исходник пересобирается при каждом вызове make. Так смена ARCH,
# HOST_COMP или флагов не оставит исполняемый файл от предыдущей конфигурации.
# На Полюсе mpicc может использовать IBM XL. Выбираем GNU для всех вызовов
# обёртки из nvcc, включая компоновку. Драйвер gcc требует явных библиотек C++ и math.
$(TARGET): $(SOURCE) $(HEADERS) FORCE
	OMPI_CC="$(MPI_CC)" $(NVCC) $(NVCCFLAGS) -std=c++11 -arch=$(ARCH) -ccbin "$(HOST_COMP)" \
		$(CPPFLAGS) -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 \
		"$(SOURCE)" $(LDFLAGS) -o "$@" $(LDLIBS) -lstdc++ -lm

FORCE:
