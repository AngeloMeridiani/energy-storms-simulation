# --- Execution Parameters ---
export OMP_NUM_THREADS=16
MPI_PROCS=4

# --- MPI Run Flags ---
MPIRUN_FLAGS = -np $(MPI_PROCS) --bind-to none
                #--map-by node:PE=32 --bind-to core 

# --- Compiler Flags ---
# Flags for MPI+OpenMP code
# Uncomment and add extra flags if you need them
MPI_OMP_EXTRA_CFLAGS = -march=native -mtune=native -mfpmath=sse -msse2 -fno-signaling-nans -fno-fast-math -fno-math-errno -fno-associative-math -fno-trapping-math -flto -O3 -ffinite-math-only -funroll-loops -fstrict-aliasing -mavx2 -mfma -ftree-vectorize
#MPI_OMP_EXTRA_LIBS =

# Flags for CUDA code
# Uncomment and add extra flags if you need them
CUDA_EXTRA_CFLAGS = -Xcompiler "-O3 -march=native"
#CUDA_EXTRA_LIBS =