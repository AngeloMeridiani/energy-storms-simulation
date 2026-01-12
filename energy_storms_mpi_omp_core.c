#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include "energy_storms.h"

#define LAYER_RADIUS 1

typedef struct {
    float max;
    int position;
} Max_wave;

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the local_layer */
static void update( float *local_layer, int layer_size, int k, int local_pos, float energy ) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the layer */
    int distance = abs(local_pos - k);
    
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
        local_layer[k] += energy_k;
}

int get_current_radius(float energy,int layer_size) {
    float r = fabs(energy)/THRESHOLD;
    int r_square = ( r*r - 1 < (float)layer_size) ? r*r-1 : (float)layer_size;;
    return (int)r_square;
}

void core( int layer_size, int num_storms, Storm *storms, float *maximum, int *positions) {
    int i, j, k;
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    int rank_sx = rank - 1;
    int rank_dx = rank + 1;
    if (size == 1) {
        rank_sx = MPI_PROC_NULL;
        rank_dx = MPI_PROC_NULL;
    } else if (rank == 0) {
        rank_sx = MPI_PROC_NULL;
    } else if (rank == size - 1) {
        rank_dx = MPI_PROC_NULL;
    }

    Max_wave* local_max_waves = (Max_wave *)malloc(sizeof(Max_wave) * num_storms);
    Max_wave* global_max_waves = NULL;
    for ( k = 0; k < num_storms; k++ ) {
        local_max_waves[k].max = -1.0f;
        local_max_waves[k].position = 0;
    }
    // calcolo dimensione degli array locali
    int local_layer_size = layer_size / size;
    int remainder = layer_size % size;
    if ( rank < (remainder) ) local_layer_size += 1;

    /* 3. Allocate memory for the local_layer and initialize to zero */
    float *local_layer = (float *)malloc( sizeof(float) * ( local_layer_size + 2) );
    float *local_layer_copy = (float *)malloc( sizeof(float) * ( local_layer_size + 2) );
    if ( local_layer == NULL || local_layer_copy == NULL ) {
        fprintf(stderr,"Error: Allocating the local_layer memory\n");
        exit( EXIT_FAILURE );
    }
    for( k=0; k<local_layer_size + 2; k++ ) local_layer[k] = 0.0f;
    for( k=0; k<local_layer_size + 2; k++ ) local_layer_copy[k] = 0.0f;

    /* 4. Storms simulation */
    int local_start;
    if (rank < remainder) {
        local_start = rank*local_layer_size;
    } else {
        local_start = remainder*(local_layer_size + 1) + ((rank-remainder) * local_layer_size); 
    }
    int local_end = local_start + local_layer_size;
    int radius;
    for( i=0; i<num_storms; i++ ) {
        /* 4.1. Add impacts energies to local_layer cells */
        /* For each particle */
        for( j=0; j<storms[i].size; j++ ) {
            /* Get impact energy (expressed in thousandths) */
            float energy = (float)storms[i].posval[j*2+1] * 1000;
            /* Get impact position */
            int global_position = storms[i].posval[j*2];
            radius = get_current_radius(energy,layer_size);
            if (global_position >= local_start - radius && global_position < local_end + radius) {
                int local_position = global_position - local_start + 1;
                int start_k = (local_position - radius < 1) ? 1 : local_position - radius;
                int end_k = (local_position + radius > local_layer_size + 1) ? local_layer_size + 1 : local_position + radius;
                for( k = start_k; k < end_k; k++ ) {
                    /* Update the energy value for the cell */
                    update( local_layer, layer_size, k, local_position, energy );
                }
            }
        }
        MPI_Request requests[4];
        for (int r=0; r<4; r++) requests[r] = MPI_REQUEST_NULL;
        // invio i valori delle celle ai bordi ai processi adiacenti
        // invio al processo rank + 1
        MPI_Isend(&local_layer[local_layer_size], 1, MPI_FLOAT, rank_dx, 0, MPI_COMM_WORLD, &requests[0]);
        // invio al processo rank - 1
        MPI_Isend(&local_layer[1], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD, &requests[1]);
        // ricevo dal processo rank + 1 
        MPI_Irecv(&local_layer_copy[local_layer_size + 1], 1, MPI_FLOAT, rank_dx, 0, MPI_COMM_WORLD, &requests[2]);
        // ricevo dal processo rank - 1
        MPI_Irecv(&local_layer_copy[0], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD, &requests[3]);
        /* 4.2. Energy relaxation between storms */
        /* 4.2.1. Copy values to the ancillary array */
        for( k=1; k<local_layer_size + 1; k++ ) {
            local_layer_copy[k] = local_layer[k];
        }
        MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);

        /* 4.2.2. Update local_layer using the ancillary values.
                  Skip updating the first and last positions */
        int start_k = (rank==0) ? 2 : 1;
        int end_k = (rank == size-1) ? local_layer_size : local_layer_size + 1;
        for( k=start_k; k<end_k; k++ ) {
            local_layer[k] = ( local_layer_copy[k-1] + local_layer_copy[k] + local_layer_copy[k+1] ) / 3.0f;
        }

        /* 4.3. Locate the maximum value in the local_layer, and its position */
        #pragma omp parallel 
        {
            float local_max = -1.0f;
            int local_position = -1;
            #pragma omp for schedule(guided,32)
            for( k=start_k; k<end_k; k++ ) {
                if ( local_layer[k] > local_max ) {
                    local_max = local_layer[k];
                    local_position = local_start - 1 + k;
                }
            }
            #pragma omp critical 
            {
                if (local_max > local_max_waves[i].max) {
                    local_max_waves[i].max = local_max;
                    local_max_waves[i].position = local_position;
                }     
            }
        }
    }
    if (rank == 0) {
        global_max_waves = (Max_wave *)malloc(sizeof(Max_wave) * num_storms);
    }
    MPI_Reduce(local_max_waves, global_max_waves, num_storms, MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (i = 0; i<num_storms; i++) {
            maximum[i] = global_max_waves[i].max;
            positions[i] = global_max_waves[i].position;
        }
        free(global_max_waves);
    }
    free(local_layer);
    free(local_layer_copy);
    free(local_max_waves);
}