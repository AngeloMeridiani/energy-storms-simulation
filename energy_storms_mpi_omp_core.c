#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include "energy_storms.h"

#define RADIUS 5

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the local_layer */
static void update( float *local_layer, int local_layer_size, int k, int pos, float energy ) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the local_layer */
    int distance = pos - k;
    if ( distance < 0 ) distance = - distance;

    /* 2. Impact cell has a distance value of 1 */
    distance = distance + 1;

    /* 3. Square root of the distance */
    /* NOTE: Real world atenuation typically depends on the square of the distance.
       We use here a tailored equation that affects a much wider range of cells */
    float atenuacion = sqrtf( (float)distance );

    /* 4. Compute attenuated energy */
    float energy_k = energy / local_layer_size / atenuacion;

    /* 5. Do not add if its absolute value is lower than the threshold */
    if ( energy_k >= THRESHOLD / local_layer_size || energy_k <= -THRESHOLD / local_layer_size )
        local_layer[k] = local_layer[k] + energy_k;
}


void core( int layer_size, int num_storms, Storm *storms, float *maximum, int *positions) {
    int i, j, k;
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    int local_layer_size = layer_size / size;
    if ( rank < (layer_size % size) ) local_layer_size += 1;

    /* 3. Allocate memory for the local_layer and initialize to zero */
    float *local_layer = (float *)malloc( sizeof(float) * ( local_layer_size + 2*RADIUS ) );
    float *local_layer_copy = (float *)malloc( sizeof(float) * ( local_layer_size + 2*RADIUS ) );
    if ( local_layer == NULL || local_layer_copy == NULL ) {
        fprintf(stderr,"Error: Allocating the local_layer memory\n");
        exit( EXIT_FAILURE );
    }
    for( k=0; k<local_layer_size; k++ ) local_layer[k] = 0.0f;
    for( k=0; k<local_layer_size; k++ ) local_layer_copy[k] = 0.0f;

    int offset = rank * local_layer_size;
    /* 4. Storms simulation */

    for( i=0; i<num_storms; i++) {
        /* 4.1. Add impacts energies to local_layer cells */
        /* For each particle */
        for( j=0; j<storms[i].size; j++ ) {
            /* Get impact energy (expressed in thousandths) */
            float energy = (float)storms[i].posval[j*2+1] * 1000;
            /* Get impact position */
            int position = storms[i].posval[j*2];
            if (position + RADIUS  >= local_layer_size && position - RADIUS < offset + local_layer_size) {
                position = position - offset + RADIUS;
            }
            int target_rank = position / local_layer_size;
            // il processo target gestisce la particella
            if (rank == target_rank) {
                /* For each cell in the local_layer */
                #pragma omp parallel for
                for( k=0; k<local_layer_size + 2*RADIUS; k++ ) {
                    /* Update the energy value for the cell */
                    update( local_layer, local_layer_size, k, position, energy );
                }
            }
        }
        // invio i dati agli ai processi adiacenti
        // chiamate non bloccanti e chiamo MPI_Wait() dopo 
        if (rank == 0) {
            // invio al processo 1
            MPI_Isend();
            // ricevo dal processo 1
            MPI_Irecv();
        } else if ( rank == size-1 ) {
            // invio al processo rank-1
            MPI_ISend();
            // ricevo dal processo rank-1
            MPI_Irecv();
        } else {
            // invio al processo rank-1
            MPI_Isend();
            // invio al processo rank+1
            MPI_Isend();
            // ricevo dal processo rank-1
            MPI_Irecv();
            // ricevo dal processo rank+1
            MPI_Irecv();
        }
        
        /* 4.2. Energy relaxation between storms */
        /* 4.2.1. Copy values to the ancillary array */
        #pragma omp parallel for
        for( k=RADIUS; k<local_layer_size + RADIUS; k++ ) {
            local_layer_copy[k] = local_layer[k];
        }

        MPI_Waitall();
        /* 4.2.2. Update local_layer using the ancillary values.
                  Skip updating the first and last positions */
        #pragma omp parallel for simd
        for( k=RADIUS+1; k<local_layer_size-1 + RADIUS; k++ )
            local_layer[k] = ( local_layer_copy[k-1] + local_layer_copy[k] + local_layer_copy[k+1] ) / 3;

        /* 4.3. Locate the maximum value in the local_layer, and its position */
        #pragma omp parallel 
        {
            int local_max = -1.0f;
            int local_position = -1;
            #pragma omp for
            for( k=RADIUS+1; k<local_layer_size-1 + RADIUS; k++ ) {
                /* Check it only if it is a local maximum */
                if ( local_layer[k] > local_layer[k-1] && local_layer[k] > local_layer[k+1] ) {
                    if ( local_layer[k] > local_max ) {
                        local_max = local_layer[k];
                        local_position = k;
                    }
                }
            }
            //aggiorno maximum[i] e positions[i]
            #pragma omp critical 
            {
                if (local_max > maximum[i]) {
                    maximum[i] = local_max;
                    positions[i] = local_position;
                }     
            }
        }
    }
    free(local_layer);
    free(local_layer_copy);
}