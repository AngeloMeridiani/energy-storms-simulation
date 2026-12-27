# Introduction
The purpose of this project is to perform a simplified simulation
of high-energy particle storms. Read the handout.pdf and use the 
sequential code (`energy_storms_seq.c`) as reference to study how the code works.

You will implement parallel versions of the code by modifying the following files:
- `energy_storms_mpi_omp_core.c` : MPI+OpenMP version
- `energy_storms_cuda_core.cu`   : CUDA version

In the submission, you are not allowed to modify any other files except those two.

To see a description of the Makefile options execute:
$ make help 

Use the input files in the `test_files` directory for your first tests.
Students are encouraged to manually write or automatically generate
their own input files for more complete tests. See a description of
the input files format in the handout.

# Credits
Code adapted from the EduHPC 2018 Peachy assignment materials
by Arturo Gonzalez-Escribano and Eduardo Rodriguez-Gutiez,
Group Trasgo, Universidad de Valladolid (Spain).

# Build & Run

## Makefile Targets
- `make all` : Build all versions (Sequential, MPI+OpenMP, CUDA)
- `make debug` : Build all versions with debug output for small arrays (`size <= 35`)
- `make clean` : Remove compiled targets and object files
- `make energy_storms_seq` : Build only the sequential version
- `make energy_storms_mpi_omp` : Build only the MPI+OpenMP version
- `make energy_storms_cuda` : Build only the CUDA version
- `make run_mpi` : Run the MPI+OpenMP version on the default test case
- `make run_cuda` : Run the CUDA version on the default test case (`srun -N 1 -n 1`)

## Configuration (`student.mk`)
- **Execution parameters**: `MPI_PROCS=4`, `OMP_NUM_THREADS=32`, `OMP_SCHEDULE=guided,64`, `OMP_PROC_BIND=spread`, `OMP_PLACES=cores`, `OMP_WAIT_POLICY=ACTIVE`, `MPIRUN_FLAGS=-np $(MPI_PROCS) --bind-to none`.
- **MPI+OpenMP compiler flags**: `-march=native -mtune=native -fprefetch-loop-arrays -fno-math-errno -fno-trapping-math -flto -O3 -ffinite-math-only -funroll-loops -ftree-vectorize`.
- **CUDA compiler flags**: `-O3 -Xcompiler "-O3 -march=native -mtune=native -mavx2 -fno-fast-math"`.

# Report Summary

Full details, code listings, and plots are available in `report.pdf` (*Multicore Programming Report*, Angelo Meridiani, 2108333, 26 Febbraio 2026).

## Profiling & Benchmarking Methodology
- **Tools**:
  - **gprof**: Initial profiling of the sequential code showed that `update` accounts for **97%** (`97.04%`, `63.90s` self) of the total execution time.
  - **`MPI_Wtime()` timers**: Used to measure partial execution times across phases of the MPI+OpenMP implementation.
  - **NVIDIA Nsight Systems**: Used to analyze CUDA kernel efficiency and compare compute time against Host–Device transfers.
- **Repeatability**: Every test configuration was run at least **5 times**.
- **Variability handling**: Speedup and efficiency metrics are computed using the **median** execution time rather than the arithmetic mean.
- **Test dataset configuration**:

| Parameter | Value |
| :--- | :--- |
| Layer Size (`L`) | `20k`, `100k`, `500k` |
| Particles per Storm | `20k` (constant per test) |
| Number of Storms | `6` (constant per test) |

## MPI Implementation
- **Domain Decomposition**: The `layer` array is partitioned across MPI processes so each rank updates the particles falling into its local domain, with two halo cells reserved at indices `0` and `local_layer_size + 1`.
- **Relaxation Phase (Halo Exchange)**: Boundary values are exchanged between neighboring ranks using persistent non-blocking calls (`MPI_Recv_init` / `MPI_Send_init`, triggered with `MPI_Startall` and finalized with `MPI_Waitall`). Interior cells are copied into `local_layer_copy` and relaxed while communication is in flight, overlapping computation and communication; boundary elements are updated after `MPI_Waitall`.
- **Local Peak Search**: A second `MPI_Startall` / `MPI_Waitall` halo exchange overlaps communication with local maximum detection over interior cells, avoiding incorrect peak detection near domain borders after relaxation.
- **Global Max Reduction**: `MPI_Reduce` with `MPI_FLOAT_INT` and `MPI_MAXLOC` collects the maximum energy and position for each storm on rank 0 (using `MPI_IN_PLACE` on rank 0).

## OpenMP Implementation
- **Update Phase**: Uses a single `#pragma omp parallel` region across storms to avoid thread-creation overhead per iteration, with `private(i, j, k)`, `shared(local_layer, local_layer_copy, local_max_particles)`, and `firstprivate(local_start, local_end, layer_size, local_layer_size)`. Work is manually partitioned among threads to avoid `#pragma omp for` overhead, and `#pragma omp simd` forces vectorization with `update` declared `inline`.
- **Relaxation Phase**: `local_layer` and `local_layer_copy` are allocated 64-byte aligned via `posix_memalign()` to match CPU cache lines and prevent split loads. The loop uses `#pragma omp for simd schedule(static) aligned(local_layer, local_layer_copy:64) safelen(64)`.
- **Peak Search**: Uses `#pragma omp for schedule(guided,64) reduction(max_wave: max_particle)` with a custom `#pragma omp declare reduction` over the `Particle` struct (`float energy; int position;`, initialized to `{-1.0f, -1}`).
- **Strong Scaling (OpenMP only, up to 32 threads)**:
  - Small (`L = 20k`): peak speedup of **17.63x** on 32 cores (OpenMP overhead weighs noticeably on execution time).
  - Large (`L = 500k`): peak speedup of **22.22x** on 32 cores (compute-bound workload keeps threads busy and masks management overhead).

## Hybrid MPI + OpenMP Implementation
- **Thread Level Safety**: Uses `MPI_THREAD_FUNNELED`. Only the master thread issues MPI calls inside `#pragma omp master`, followed by an explicit `#pragma omp barrier` where synchronization is required.
- **Strong Scaling (1 to 128 cores)**:

| Test Case | 16 cores | 32 cores | 64 cores | 128 cores |
| :--- | :---: | :---: | :---: | :---: |
| Small (`L = 20k`) | 13.98x | 24.38x | 38.39x | 55.78x |
| Medium (`L = 100k`) | 15.34x | 30.57x | 57.05x | 84.08x |
| Large (`L = 500k`) | — | 30.69x | 60.92x | 95.55x |

  The hybrid MPI+OpenMP implementation outperforms both standalone MPI and standalone OpenMP, and is the only version that scales effectively up to 128 cores.
- **Weak Scaling**: Keeping workload per thread constant (5k and 10k cells/thread while doubling `L`), efficiency stays above **93%** (5k/thread) and **87%** (10k/thread) up to 64 cores. At 128 cores, efficiency drops to **72.1%** (5k/thread) and **48%** (10k/thread) due to network latency, memory bandwidth saturation, and MPI overhead.
- **Profiling (4 MPI processes × 32 threads, median partial times)**:

| Execution Phase | Time (s) | Share |
| :--- | :---: | :---: |
| Update (primary computation) | `0.0923` | `≈ 91.3%` |
| Wait (Halo Exchange / `MPI_Waitall`) | `0.0078` | `≈ 7.7%` |
| Reduce (global maximum) | `0.0008` | `≈ 0.8%` |
| Copy / Relax / Local Max | `0.0002` | `≈ 0.2%` |

  These numbers confirm that the hybrid version is strongly **compute-bound** and that non-blocking communications effectively hide most halo-exchange overhead.
- **Limitations & Discarded Approaches**:
  - Parallelizing only the `layer` array (not individual particles) leaves a sequential fraction that limits maximum speedup under Amdahl's Law.
  - Parallelizing across particles causes floating-point non-associativity errors that accumulate across storms (up to `10^-3` by the 6th storm).
  - A fixed-point scaling approach (e.g., multiplying by `2^28`) failed to reproduce correct values and was discarded.
  - Converting arrays from `float` to `double` yielded mathematically more precise values that still diverged from the expected reference output.

## CUDA Implementation
- **Organization**: Structured around **3 kernels**, each launched with block size **128** (optimal execution time). Device memory is allocated with `cudaMalloc` / `cudaMemset` and checked with a `CUDA_CHECK` macro.
- **Kernels**:
  - `update_kernel`: Uses a *gather* approach where each thread updates one layer cell by iterating over all particles in the storm (summing in deterministic order). Avoids race conditions and heavy `atomicAdd()` usage while producing contiguous writes. `update` is declared `__device__ static` with a `__restrict__` pointer.
  - `relaxation_kernel`: 1D stencil using shared memory (`__shared__ float temp[BLOCK_SIZE + 2]`) to cache tile values plus left/right halos (loaded by `threadIdx.x < 1`), synchronized with `__syncthreads()` to prevent RAW hazards and reduce global memory reads.
  - `reduce_max_kernel`: Tree reduction in shared memory (`shared_max[BLOCK_SIZE]`, `shared_positions[BLOCK_SIZE]`) with `O(log₂ n)` steps per block, invoked recursively until a single block produces the final maximum and position for the storm.
- **Profiling (NVIDIA Nsight Systems, Quadro RTX 6000)**:
  - **99.7%** kernel execution time vs. **0.3%** memory operations (83.1% HtoD memcpy, 9.7% DtoD memcpy, 4.4% Memset, 2.9% DtoH memcpy).
  - Kernel breakdown: **99.8%** `update_kernel`, **0.2%** `reduce_max_kernel`, **<0.1%** `relaxation_kernel`.
  - `update_kernel` uses **20 registers/thread** (`20 × 128 = 2560` registers/block), achieving **100% theoretical occupancy** and maximizing latency hiding.
- **Performance vs. Sequential CPU**:

| Test Case | CPU Sequential (s) | CUDA (s) | Speedup |
| :--- | :---: | :---: | :---: |
| `L = 20k` | `7.406` | `0.035` | **209x** |
| `L = 100k` | `37.195` | `0.077` | **485x** |
| `L = 500k` | `186.433` | `0.171` | **1093x** |

  Because the workload is strongly compute-bound, speedup increases sharply with `L` as enough threads saturate the GPU ALUs and amortize kernel launch overhead.
