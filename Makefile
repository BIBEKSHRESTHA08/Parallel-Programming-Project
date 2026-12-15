# module purge; module load gcc/14.2.0
# make USE_GMP=1 ; make test
.RECIPEPREFIX = >
CC     = gcc
CFLAGS = -O3 -std=c11 -fopenmp -Wall -Wextra
LDLIBS = -fopenmp
ifeq ($(USE_GMP),1)
CFLAGS += -DUSE_GMP
LDLIBS += -lgmp
endif
ifdef GMP_DIR
CFLAGS  += -I$(GMP_DIR)/include
LDFLAGS += -L$(GMP_DIR)/lib -Wl,-rpath,$(GMP_DIR)/lib
endif
LIB   = src/common.c src/adders.c src/madd.c
HDR   = src/common.h src/adders.h src/madd.h
PROGS = bin/bench_add bin/test_seq bin/test_omp bin/bw_ceiling bin/test_madd bin/bench_madd

all: $(PROGS)
bin/%: src/%.c $(LIB) $(HDR)
> mkdir -p bin
> $(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIB) $(LDLIBS)
test: bin/test_seq bin/test_omp
> ./bin/test_seq results/seq_dump.txt
> python3 tests/check_seq.py results/seq_dump.txt
> ./bin/test_omp
> ./bin/test_madd
clean:
> rm -rf bin
.PHONY: all test clean

# ---- GPU (Phase 3): module purge; module load cuda/12.6.0 gcc/13.2.0 ; make gpu ----
NVCC    = nvcc
NVFLAGS = -O3 -std=c++17 -gencode arch=compute_70,code=sm_70 \
          -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90 \
          -Xcompiler -fopenmp
gpu: bin/bench_gpu
bin/bench_gpu: src/bench_gpu.cu $(LIB) $(HDR)
> mkdir -p bin
> gcc -O3 -std=c11 -fopenmp -c src/common.c -o bin/common_gpu.o
> gcc -O3 -std=c11 -fopenmp -c src/adders.c -o bin/adders_gpu.o
> $(NVCC) $(NVFLAGS) -o $@ src/bench_gpu.cu bin/common_gpu.o bin/adders_gpu.o -lgomp
.PHONY: gpu

# ---- GPU multi-operand (Phase 4b): module load cuda/12.6.0 gcc/13.2.0 ; make gpumadd ----
gpumadd: bin/bench_gpu_madd
bin/bench_gpu_madd: src/bench_gpu_madd.cu src/bench_gpu.cu $(LIB) $(HDR)
> mkdir -p bin
> gcc -O3 -std=c11 -fopenmp -c src/common.c -o bin/common_gpu.o
> gcc -O3 -std=c11 -fopenmp -c src/adders.c -o bin/adders_gpu.o
> gcc -O3 -std=c11 -fopenmp -c src/madd.c -o bin/madd_gpu.o
> $(NVCC) $(NVFLAGS) -o $@ src/bench_gpu_madd.cu bin/common_gpu.o bin/adders_gpu.o bin/madd_gpu.o -lgomp
.PHONY: gpumadd

# ---- MPI (Step 7): module purge; module load openmpi/4.1.7-gcc12 ; make mpi ----
mpi: bin/mpi_add
bin/mpi_add: src/mpi_add.c $(LIB) $(HDR)
> mkdir -p bin
> mpicc -O3 -std=c11 -fopenmp -Wall -Wextra -o $@ src/mpi_add.c src/common.c src/adders.c -fopenmp
.PHONY: mpi
