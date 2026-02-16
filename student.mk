# --- Execution Parameters ---
export OMP_NUM_THREADS=4
#export OMP_PROC_BIND=CLOSE
#export OMP_PLACES=cores
#export OMP_WAIT_POLICY=ACTIVE
MPI_PROCS=2

# --- MPI Run Flags ---
MPIRUN_FLAGS = -np $(MPI_PROCS) --bind-to none --oversubscribe
#--map-by ppr:2:socket:PE=8 --bind-to core --oversubscribe

# --- Compiler Flags ---
# Flags for MPI+OpenMP code
# Uncomment and add extra flags if you need them
MPI_OMP_EXTRA_CFLAGS = -march=native -mtune=native -fprefetch-loop-arrays -fno-math-errno -fno-trapping-math -flto -O3 -ffinite-math-only -funroll-loops -ftree-vectorize
#MPI_OMP_EXTRA_LIBS = 

# Flags for CUDA code
# Uncomment and add extra flags if you need them
CUDA_EXTRA_CFLAGS = -O3 -Xcompiler "-O3 -march=native -mtune=native -mavx2 -fno-fast-math"
#CUDA_EXTRA_LIBS =