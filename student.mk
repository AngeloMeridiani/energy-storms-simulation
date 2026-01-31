# --- Execution Parameters ---
export OMP_NUM_THREADS=32
MPI_PROCS=4

# --- MPI Run Flags ---
MPIRUN_FLAGS = -np $(MPI_PROCS) \
                --map-by ppr:1:node:PE=32 --bind-to none --oversubscribe 

# --- Compiler Flags ---
# Flags for MPI+OpenMP code
# Uncomment and add extra flags if you need them
MPI_OMP_EXTRA_CFLAGS = -march=native -mtune=native -fno-fast-math -fno-math-errno -fno-associative-math -fno-trapping-math -flto -O3 -ffinite-math-only -funroll-loops 
#MPI_OMP_EXTRA_LIBS =

# Flags for CUDA code
# Uncomment and add extra flags if you need them
CUDA_EXTRA_CFLAGS = -Xcompiler "-O3 -march=native"
#CUDA_EXTRA_LIBS =