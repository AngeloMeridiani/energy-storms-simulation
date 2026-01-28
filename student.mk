# --- Execution Parameters ---
export OMP_NUM_THREADS=16
MPI_PROCS=8

# --- MPI Run Flags ---
MPIRUN_FLAGS = -np $(MPI_PROCS) \
               --map-by socket --bind-to socket 

# --- Compiler Flags ---
# Flags for MPI+OpenMP code
# Uncomment and add extra flags if you need them
MPI_OMP_EXTRA_CFLAGS = -march=native -fno-math-errno -fno-trapping-math -flto -O3 -ffinite-math-only
#MPI_OMP_EXTRA_LIBS =

# Flags for CUDA code
# Uncomment and add extra flags if you need them
CUDA_EXTRA_CFLAGS = --ptxas-options=-v -Xcompiler "-O3 -march=native"
#CUDA_EXTRA_LIBS =