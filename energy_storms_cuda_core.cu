#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cfloat>
#include "energy_storms.h"
#include <cuda.h>

#define BLOCK_SIZE 256
#define CUDA_CHECK(call, err_msg) \
do { \
    cudaError_t err = cudaSuccess; \
    err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "Cuda error: %s (error code: %d -> %s)!\n", err_msg, err ,cudaGetErrorString(err)); \
        cudaDeviceReset(); \
        exit(EXIT_FAILURE); \
    }   \
} while(0)

__global__ static void update_kernel( float * __restrict__ layer, int layer_size, int start_k, int end_k, int pos, float energy );
__global__ void relaxation_kernel(float* d_layer, float* d_layer_copy, int layer_size);
__global__ void reduce_max_kernel(float* __restrict__ d_layer, int layer_size, float* __restrict__ maximum, int* __restrict__ position);
static int get_current_radius(float energy, int layer_size);

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the h_layer */
__global__ static void update_kernel( float * __restrict__ layer, int layer_size, int start_k, int end_k, int pos, float energy ) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the h_layer */
    int idx = (blockDim.x * blockIdx.x + threadIdx.x) + start_k;
    if (idx >= end_k) return;
    int distance = pos - idx;
    if ( distance < 0 ) distance = - distance;
    /* 2. Impact cell has a distance value of 1 */
    distance = distance + 1;
    /* 3. Square root of the distance */
    /* NOTE: Real world atenuation typically depends on the square of the distance.
       We use here a tailored equation that affects a much wider range of cells */
    float atenuacion = sqrtf( (float)distance );
    /* 4. Compute attenuated energy */
    float energy_k = energy / layer_size / atenuacion;
    /* 5. Do not add if its absolute value is lower than the threshold */
    if ( energy_k >= THRESHOLD / layer_size || energy_k <= -THRESHOLD / layer_size )
        layer[idx] = layer[idx] + energy_k;
}

__global__ void relaxation_kernel(float* d_layer, float* d_layer_copy, int layer_size) {
    __shared__ float temp[BLOCK_SIZE + 2];
    int gidx = (blockIdx.x * blockDim.x + threadIdx.x) + 1;
    int lidx = threadIdx.x + 1;
    temp[lidx] = d_layer_copy[gidx];
    if (threadIdx.x < 1) {
        temp[lidx - 1] = d_layer_copy[lidx - 1];
        temp[BLOCK_SIZE + 1] = d_layer_copy[BLOCK_SIZE + 1];
    }
    __syncthreads();
    if (gidx < layer_size-1) {
        d_layer[gidx] = (temp[lidx - 1] + temp[lidx] + temp[lidx + 1]) / 3; 
    }
}

__global__ void reduce_max_kernel(float* __restrict__ d_layer, int layer_size, float* __restrict__ d_partial_max, int* __restrict__ d_partial_positions) { 
    __shared__ float shared_max[BLOCK_SIZE];
    __shared__ int shared_positions[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx<layer_size) {
        shared_max[t] = d_layer[idx];
        shared_positions[t] = idx;
    } else {
        shared_max[t] = -FLT_MAX;
        shared_positions[t] = -1;
    }
    for (unsigned int stride = blockDim.x/2; stride>=1; stride/=2) {
        __syncthreads();
        if (t<stride) {
            if ( shared_max[t+stride] > shared_max[t] ) { 
                shared_max[t] = shared_max[t+stride];
                shared_positions[t] = shared_positions[t+stride];
            }
        }
    }
    if (t == 0) {
        d_partial_max[blockIdx.x] = shared_max[0];
        d_partial_positions[blockIdx.x] = shared_positions[0];
    }
}

__global__ void final_reduce_max_kernel(float* __restrict__ partial_max, int* __restrict__ partial_positions, const int size, float* d_max_result, int* d_pos_result) {
    __shared__ float shared_max[BLOCK_SIZE];
    __shared__ int shared_positions[BLOCK_SIZE];
    unsigned int t = threadIdx.x;
    unsigned int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx<size) {
        shared_max[t] = partial_max[idx];
        shared_positions[t] = partial_positions[idx];
    } else {
        shared_max[t] = -FLT_MAX;
        shared_positions[t] = -1;
    }
    for (unsigned int stride = size/2; stride>=1; stride/=2) {
        __syncthreads();
        if (t<stride) {
            if ( shared_max[t+stride] > shared_max[t] ) { 
                shared_max[t] = shared_max[t+stride];
                shared_positions[t] = shared_positions[t+stride];
            }
        }
    }
    if (t == 0) {
        *d_max_result = shared_max[0];
        *d_pos_result = shared_positions[0];
    }
}

static int get_current_radius(float energy, int layer_size) {
    float r = fabs(energy)/THRESHOLD;
    int r_square = ( r*r - 1 < (float)layer_size) ? r*r-1 : (float)layer_size;;
    return (int)r_square;
}

void core(int layer_size, int num_storms, Storm *storms, float *maximum, int *positions) {
    cudaError_t err = cudaSuccess;
    int i, j, k;
    int size = layer_size * sizeof(float);
    int blocksPerGrid = (layer_size  + BLOCK_SIZE - 1) / BLOCK_SIZE;
    /* 3. Allocate memory for the host vector and initialize to zero */
    float* h_partial_max = NULL;
    CUDA_CHECK( cudaMallocHost((void**)&h_partial_max, blocksPerGrid*sizeof(float)), "Failed to allocate host vector" );
    int* h_partial_positions = NULL;
    CUDA_CHECK( cudaMallocHost((void**)&h_partial_max, blocksPerGrid*sizeof(int)), "Failed to allocate host vector" );
    /* Allocate memory for the device vector and initialize to zero */    
    float *d_layer = NULL;
    CUDA_CHECK ( cudaMalloc((void **)&d_layer, size), "Failed to allocate device vector" );
    float *d_layer_copy = NULL;
    CUDA_CHECK ( cudaMalloc((void **)&d_layer_copy, size), "Failed to allocate device vector" );
    float* d_maximum = NULL;
    CUDA_CHECK ( cudaMalloc((void**)&d_maximum, num_storms*sizeof(float)), "Failed to allocate device maximum vector" );
    int* d_positions = NULL;
    CUDA_CHECK ( cudaMalloc((void**)&d_positions, num_storms*sizeof(int)), "Failed to allocate device positions vector" );
    float *d_partial_max = NULL;
    CUDA_CHECK ( cudaMalloc((void**)&d_partial_max, blocksPerGrid*sizeof(float)), "Failed to allocate device partial_max vector" );
    int* d_partial_positions = NULL;
    CUDA_CHECK ( cudaMalloc((void**)&d_partial_positions, blocksPerGrid*sizeof(int)), "Failed to allocate device partial_positions vector" );
    /* 4. Storms simulation */
    for( i=0; i<num_storms; i++) {
        /* 4.1. Add impacts energies to layer cells */
        /* For each particle */
        for( j=0; j<storms[i].size; j++ ) {
            /* Get impact energy (expressed in thousandths) */
            float energy = (float)storms[i].posval[j*2+1] * 1000;
            /* Get impact position */
            int position = storms[i].posval[j*2];
            int radius = get_current_radius(energy, layer_size);
            int start_k = (position - radius < 0) ? 0 : position - radius;
            int end_k = (position + radius > layer_size) ? layer_size : position + radius;
            blocksPerGrid = ((end_k - start_k) + BLOCK_SIZE - 1) / BLOCK_SIZE;
            /* For each cell in the layer */ 
            /* Update the energy value for the cell */
            update_kernel<<< blocksPerGrid, BLOCK_SIZE >>>( d_layer, layer_size, start_k, end_k, position, energy );
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "Failed to launch update kernel (error code: %d -> %s)!\n", err, cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        }
        /* 4.2. Energy relaxation between storms */
        /* 4.2.1. Copy values to the ancillary array */
        cudaMemcpy(d_layer_copy, d_layer, size, cudaMemcpyDeviceToDevice);
        /* 4.2.2. Update h_layer using the ancillary values.
                  Skip updating the first and last positions */
        blocksPerGrid = (layer_size-2 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        relaxation_kernel<<< blocksPerGrid, BLOCK_SIZE >>> (d_layer, d_layer_copy, layer_size);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to launch relaxation kernel (error code: %d -> %s)!\n", err, cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
        /* 4.3. Locate the maximum value in the h_layer, and its position */
        reduce_max_kernel <<< blocksPerGrid, BLOCK_SIZE >>> (d_layer, layer_size, d_partial_max, d_partial_positions);
        //final_reduce_max_kernel <<< 1 , BLOCK_SIZE >>> (d_partial_max, d_partial_positions, BLOCK_SIZE, &d_maximum[i], &d_positions[i]);
        cudaMemcpy(h_partial_max, d_partial_max, blocksPerGrid, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_partial_positions, d_partial_positions, blocksPerGrid, cudaMemcpyDeviceToHost);
        for( k=1; k<blocksPerGrid-1; k++ ) {
            /* Check it only if it is a local maximum */
            if ( h_partial_max[k] > h_partial_max[k-1] && h_partial_max[k] > h_partial_max[k+1] ) {
                if ( h_partial_max[k] > maximum[i] ) {
                    maximum[i] = h_partial_max[k];
                    positions[i] = h_partial_positions[k];
                }
            }
        }
    }
    cudaMemcpy(maximum, d_maximum, num_storms, cudaMemcpyDeviceToHost);
    cudaMemcpy(positions, d_positions, num_storms, cudaMemcpyDeviceToHost);
    cudaFreeHost(h_partial_max);
    cudaFreeHost(h_partial_positions);
    cudaFree(d_maximum);
    cudaFree(d_positions);
    cudaFree(d_partial_max);
    cudaFree(d_partial_positions);
    cudaFree(d_layer);          
    cudaFree(d_layer_copy);
    cudaDeviceReset();
}