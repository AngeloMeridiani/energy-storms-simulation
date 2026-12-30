#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cfloat>
#include "energy_storms.h"
#include <cuda.h>

#define BLOCK_SIZE 128
#define CUDA_CHECK(call, err_msg) \
do { \
    cudaError_t err = cudaSuccess; \
    err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "Cuda error: %s (error code: %d -> %s)\n", err_msg, err, cudaGetErrorString(err)); \
        cudaDeviceReset(); \
        exit(EXIT_FAILURE); \
    }   \
} while(0)

__global__ void update_kernel(float * __restrict__ layer, int layer_size, const int storm_size, int* __restrict__ storm_posval);
__device__ static void update( float * __restrict__ layer, int layer_size, int k, int pos, float energy );
__global__ void relaxation_kernel(float* __restrict__ d_layer, float* __restrict__ d_layer_copy, int layer_size);
__global__ void reduce_max_kernel(float* __restrict__ d_max_in, int* __restrict__ d_pos_in, int size, float* __restrict__ d_max_out, int* __restrict__ d_pos_out);
__device__ long long get_current_radius(float energy);

__global__ void update_kernel( float * __restrict__ layer, int layer_size, const int storm_size, int* __restrict__ storm_posval ) {
    // For each cell in the layer 
    // Update the energy value for the cell
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= layer_size) return;
    #pragma unroll
    for(int k = 0; k < storm_size; k++) {
        // Get impact energy (expressed in thousandths) 
        float energy = (float)storm_posval[k*2+1] * 1000;
        // Get impact position 
        int position = storm_posval[k*2];
        energy = energy / layer_size;
        update(layer, 
            layer_size, 
            idx, 
            position, 
            energy); 
    }
}

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the h_layer */
__device__ static void update( float * __restrict__ layer, int layer_size, int k, int pos, float energy ) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the h_layer */
    int distance = pos - k;
    if ( distance < 0 ) distance = - distance;
    /* 2. Impact cell has a distance value of 1 */
    distance = distance + 1;
    /* 3. Square root of the distance */
    /* NOTE: Real world atenuation typically depends on the square of the distance.
       We use here a tailored equation that affects a much wider range of cells */
    float atenuacion = sqrtf( (float)distance );
    /* 4. Compute attenuated energy */
    float energy_k = energy / atenuacion;
    /* 5. Do not add if its absolute value is lower than the threshold */
    if ( energy_k >= THRESHOLD / layer_size || energy_k <= -THRESHOLD / layer_size ) {
        layer[k] = layer[k] + energy_k;
    }
}

__global__ void relaxation_kernel(float* __restrict__ d_layer, float* __restrict__ d_layer_copy, int layer_size) {
    __shared__ float temp[BLOCK_SIZE + 2];
    int gidx = (blockIdx.x * blockDim.x + threadIdx.x) + 1;
    int lidx = threadIdx.x + 1;
    temp[lidx] = d_layer_copy[gidx];
    if (threadIdx.x < 1) {
        temp[lidx - 1] = d_layer_copy[gidx - 1];
        temp[lidx + BLOCK_SIZE] = d_layer_copy[gidx + BLOCK_SIZE];
    }
    __syncthreads(); 
    if (gidx < layer_size-1) {
        d_layer[gidx] = (temp[lidx - 1] + temp[lidx] + temp[lidx + 1]) / 3; 
    }
}

__global__ void reduce_max_kernel(float* __restrict__ d_max_in, int* __restrict__ d_pos_in, int size, float* __restrict__ d_max_out, int* __restrict__ d_pos_out) { 
    __shared__ float shared_max[BLOCK_SIZE];
    __shared__ int shared_positions[BLOCK_SIZE];
    unsigned int tidx = threadIdx.x;
    unsigned int gidx = blockDim.x * blockIdx.x + threadIdx.x;
    shared_max[tidx] = -FLT_MAX;
    shared_positions[tidx] = -1;
    // True Branch per la prima chiamata del kernel
    if (d_pos_in == NULL) {
        if (gidx > 1 && gidx < size - 2) {
            shared_max[tidx] = d_max_in[gidx];
            shared_positions[tidx] = gidx;
        }
    // False Branch per le successive chiamate
    } else {
        if (gidx < size) {
            shared_max[tidx] = d_max_in[gidx];
            shared_positions[tidx] = d_pos_in[gidx];
        }
    }
    for (unsigned int stride = blockDim.x/2; stride>=1; stride/=2) {
        __syncthreads();
        if (tidx<stride) {
            if ( shared_max[tidx+stride] > shared_max[tidx+stride-1] && shared_max[tidx+stride] > shared_max[tidx+stride+1] ) {
                if ( shared_max[tidx+stride] > shared_max[tidx] ) { 
                    shared_max[tidx] = shared_max[tidx+stride];
                    shared_positions[tidx] = shared_positions[tidx+stride];
                }
            }
        }
    }
    if (tidx == 0) {
        d_max_out[blockIdx.x] = shared_max[0];
        d_pos_out[blockIdx.x] = shared_positions[0];
    }
}


void core(int layer_size, int num_storms, Storm *storms, float *maximum, int *positions) {
    cudaError_t err = cudaSuccess;
    int i;
    int size = layer_size * sizeof(float);
    int blocksPerGrid = (layer_size  + BLOCK_SIZE - 1) / BLOCK_SIZE;
    /* 3. Allocate memory for the device vector and initialize to zero */
    float *d_layer = NULL;
    CUDA_CHECK( 
        cudaMalloc((void**)&d_layer, size), 
        "Failed to allocate device vector" 
    );
    CUDA_CHECK( 
        cudaMemset(d_layer, 0, size), 
        "Failed memset d_layer vector" 
    );
    float *d_layer_copy = NULL;
    CUDA_CHECK( 
        cudaMalloc((void**)&d_layer_copy, size), 
        "Failed to allocate device vector" 
    );
    CUDA_CHECK( 
        cudaMemset(d_layer_copy, 0, size), 
        "Failed memset d_layer_copy vector" 
    );
    float* d_maximum = NULL;
    CUDA_CHECK( 
        cudaMalloc((void**)&d_maximum, num_storms*sizeof(float)), 
        "Failed to allocate device maximum vector" 
    );
    int* d_positions = NULL;
    CUDA_CHECK( 
        cudaMalloc((void**)&d_positions, num_storms*sizeof(int)), 
        "Failed to allocate device positions vector" 
    );
    float *d_partial_max = NULL;
    CUDA_CHECK( 
        cudaMalloc((void**)&d_partial_max, blocksPerGrid*sizeof(float)), 
        "Failed to allocate device partial_max vector" 
    );
    int* d_partial_positions = NULL;
    CUDA_CHECK( 
        cudaMalloc((void**)&d_partial_positions, blocksPerGrid*sizeof(int)), 
        "Failed to allocate device partial_positions vector" 
    );
    /* 4. Storms simulation */
    int max_storm_size = 0;
    for ( i = 0; i < num_storms; i++) {
        if (storms[i].size > max_storm_size) {
            max_storm_size = storms[i].size;
        }
    }
    int* d_storm_posval = NULL;
    CUDA_CHECK(
        cudaMalloc((void**)&d_storm_posval, sizeof(int) * max_storm_size * 2),
        "Failed to allocate storm particles"
    );
    for( i=0; i<num_storms; i++) {
        /* 4.1. Add impacts energies to layer cells */
        /* For each particle */
        CUDA_CHECK(
            cudaMemcpy(d_storm_posval, storms[i].posval, sizeof(int) * storms[i].size * 2, cudaMemcpyHostToDevice),
            "Failed to copy storm particles"
        );
        blocksPerGrid = (layer_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        update_kernel<<< blocksPerGrid, BLOCK_SIZE >>>( 
            d_layer, 
            layer_size,
            storms[i].size,
            d_storm_posval
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to launch update kernel %d (error code: %d -> %s)!\n", i, err, cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
        /* 4.2. Energy relaxation between storms */
        /* 4.2.1. Copy values to the ancillary array */
        CUDA_CHECK(
            cudaMemcpy(d_layer_copy, d_layer, size, cudaMemcpyDeviceToDevice),
            "Failed to copy layer copy"
        );
        /* 4.2.2. Update h_layer using the ancillary values.
                  Skip updating the first and last positions */
        blocksPerGrid = (layer_size-2 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        relaxation_kernel<<< blocksPerGrid, BLOCK_SIZE >>> (d_layer, d_layer_copy, layer_size);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to launch relaxation kernel %d (error code: %d -> %s)!\n", i, err, cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
        /* 4.3. Locate the maximum value in the h_layer, and its position */
        int reduce_size = layer_size;
        blocksPerGrid = (reduce_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        reduce_max_kernel <<< blocksPerGrid, BLOCK_SIZE >>> 
            (d_layer, NULL, reduce_size, d_partial_max, d_partial_positions);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to launch reduce kernel %d (error code: %d -> %s)!\n", i, err, cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
        reduce_size = blocksPerGrid;
        blocksPerGrid = (reduce_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        while (blocksPerGrid > 1) {
            reduce_max_kernel <<< blocksPerGrid, BLOCK_SIZE >>> 
                (d_partial_max, d_partial_positions, reduce_size, d_partial_max, d_partial_positions);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "Failed to launch reduce kernel %d (error code: %d -> %s)!\n", i, err, cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
            reduce_size = blocksPerGrid;
            blocksPerGrid = (reduce_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        }
        reduce_max_kernel <<< 1, BLOCK_SIZE >>> 
            (d_partial_max, d_partial_positions, reduce_size, &d_maximum[i], &d_positions[i]);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to launch reduce kernel (error code: %d -> %s)!\n", err, cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
    }
    cudaFree(d_storm_posval);
    CUDA_CHECK(
        cudaMemcpy(maximum, d_maximum, num_storms*sizeof(float), cudaMemcpyDeviceToHost), 
        "Failed to copy device maximum vector to host maximum vector"
    );
    CUDA_CHECK( 
        cudaMemcpy(positions, d_positions, num_storms*sizeof(int), cudaMemcpyDeviceToHost),
        "Failed to copy device positions vector to host positions vector"
    );
    cudaFree(d_maximum);
    cudaFree(d_positions);
    cudaFree(d_partial_max);
    cudaFree(d_partial_positions);
    cudaFree(d_layer);          
    cudaFree(d_layer_copy);
}