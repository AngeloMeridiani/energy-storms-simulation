#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "energy_storms.h"
#include <cuda.h>

#define BLOCK_SIZE 256

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the h_layer */
__global__ static void update_kernel( float *__restrict__ layer, int layer_size, int start_k, int end_k, int pos, float energy ) {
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

__global__ void stencil_kernel(float* d_layer, float* d_layer_copy, int layer_size) {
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

//__global__ void check_max_kernel(float* d_layer, float* d_layer_copy, int layer_size);

int get_current_radius(float energy, int layer_size) {
    float r = fabs(energy)/THRESHOLD;
    int r_square = ( r*r - 1 < (float)layer_size) ? r*r-1 : (float)layer_size;;
    return (int)r_square;
}

void core(int layer_size, int num_storms, Storm *storms, float *maximum, int *positions) {
    cudaError_t err = cudaSuccess;
    int i, j, k;
    int size = layer_size * sizeof(float);
    /* 3. Allocate memory for the h_layer and initialize to zero */
    float* h_layer = NULL;
    float* h_layer_copy = NULL;
    err = cudaMallocHost((void**)&h_layer, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate host layer (error code %s)!\n", cudaGetErrorString(err));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
    for( k=0; k<layer_size; k++ ) h_layer[k] = 0.0f;
    err = cudaMallocHost((void**)&h_layer_copy, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate host layer copy (error code %s)!\n", cudaGetErrorString(err));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
    for( k=0; k<layer_size; k++ ) h_layer_copy[k] = 0.0f;
    // alloco memoria al device
    float *d_layer = NULL;
    float *d_layer_copy = NULL;
    err = cudaMalloc((void **)&d_layer, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device vector (error code %s)!\n", cudaGetErrorString(err));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
    err = cudaMalloc((void**)&d_layer_copy, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device vector copy (error code %s)!\n", cudaGetErrorString(err));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }

    float* d_maximum = NULL;
    err = cudaMalloc((void**)&d_maximum, num_storms);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device maximum array (error code %s)!\n", cudaGetErrorString(err));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
    int* d_positions = NULL;
    err = cudaMalloc((void**)&d_positions, num_storms);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device positions array (error code %s)!\n", cudaGetErrorString(err));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
    // alloco dimensione blocco e griglia
    int blocksPerGrid;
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
                fprintf(stderr, "Failed to launch update kernel (error code %s)!\n", cudaGetErrorString(err));
                exit(EXIT_FAILURE);
            }
        }
        /* 4.2. Energy relaxation between storms */
        /* 4.2.1. Copy values to the ancillary array */
        cudaMemcpy(d_layer_copy, d_layer, size, cudaMemcpyDeviceToDevice);
        /* 4.2.2. Update h_layer using the ancillary values.
                  Skip updating the first and last positions */
        blocksPerGrid = (layer_size-2 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        stencil_kernel<<< blocksPerGrid, BLOCK_SIZE >>> (d_layer, d_layer_copy, layer_size);
        if (err != cudaSuccess) {
            fprintf(stderr, "Failed to launch stencil kernel (error code %s)!\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
        /* 4.3. Locate the maximum value in the h_layer, and its position */
        //check_max_kernel <<< blocksPerGrid, BLOCK_SIZE >>> (d_layer, d_layer_copy, layer_size);
        cudaMemcpy(h_layer, d_layer, size, cudaMemcpyDeviceToHost);
        for( k=1; k<layer_size-1; k++ ) {
            /* Check it only if it is a local maximum */
            if ( h_layer[k] > h_layer[k-1] && h_layer[k] > h_layer[k+1] ) {
                if ( h_layer[k] > maximum[i] ) {
                    maximum[i] = h_layer[k];
                    positions[i] = k;
                }
            }
        }
    }
    cudaFreeHost(h_layer);      
    cudaFreeHost(h_layer_copy);
    cudaFree(d_maximum);
    cudaFree(d_positions);
    cudaFree(d_layer);          
    cudaFree(d_layer_copy);
    cudaDeviceReset();
}