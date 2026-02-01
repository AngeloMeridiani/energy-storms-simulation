# --- Execution Parameters ---
export OMP_NUM_THREADS=16
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export OMP_WAIT_POLICY=ACTIVE
MPI_PROCS=4

# --- MPI Run Flags ---
MPIRUN_FLAGS = -np $(MPI_PROCS) \
               --map-by ppr:1:socket:PE=16 --bind-to core 

# --- Compiler Flags ---
# Flags for MPI+OpenMP code
# Uncomment and add extra flags if you need them
MPI_OMP_EXTRA_CFLAGS = -march=native -fno-math-errno -fno-trapping-math -flto -O3 -ffinite-math-only
#MPI_OMP_EXTRA_LIBS =

# Flags for CUDA code
# Uncomment and add extra flags if you need them
CUDA_EXTRA_CFLAGS = --ptxas-options=-v -Xcompiler "-O3 -march=native"
#CUDA_EXTRA_LIBS =