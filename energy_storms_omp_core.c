#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "energy_storms.h"
#include <omp.h>

typedef struct {
    float energy;
    int position;
} Particle;

#pragma omp declare reduction(max_wave : Particle : \
    omp_out = (omp_in.energy > omp_out.energy) ? omp_in : omp_out) \
    initializer(omp_priv = {-1.0f, -1})

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the layer */
static inline void update( float *layer, int layer_size, int k, int pos, float energy ) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the layer */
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
    if ( energy_k >= THRESHOLD / layer_size || energy_k <= -THRESHOLD / layer_size )
        layer[k] = layer[k] + energy_k;
}


void core(int layer_size, int num_storms, Storm *storms, float *maximum, int *positions) {
    int i, j, k;
    float *restrict local_layer = NULL;
    float *restrict local_layer_copy = NULL;
    if ( posix_memalign((void**)&local_layer, 64, (layer_size) * sizeof(float))!=0 || 
            posix_memalign((void**)&local_layer_copy, 64, (layer_size) * sizeof(float))!=0 ) {
        exit(EXIT_FAILURE);
    }
    #pragma omp parallel for schedule(static)
    for(k = 0; k<layer_size; k++) {
        local_layer[k] = 0.0f;
        local_layer_copy[k] = 0.0f;
    }
    Particle max_particle;
    /* 4. Storms simulation */
    #pragma omp parallel private(i,j,k) shared(local_layer,local_layer_copy) \
        firstprivate(layer_size)
    {
        int thread_num = omp_get_thread_num();
        int num_threads = omp_get_num_threads();
        
        // Divisione corretta del lavoro per coprire TUTTO il layer [0, layer_size)
        int thread_layer_size = layer_size / num_threads;
        int remainder = layer_size % num_threads;
        
        // Calcolo start e end senza saltare la cella 0
        int thread_start = thread_num * thread_layer_size + (thread_num < remainder ? thread_num : remainder);
        int thread_end = thread_start + thread_layer_size + (thread_num < remainder ? 1 : 0);
        for( i=0; i<num_storms; i++ ) {
            /* 4.1. Add impacts energies to local_layer cells */
            /* For each particle */
            #pragma omp single
            {
                max_particle.energy = -1.0f;
                max_particle.position = -1;
            }
            //t_start = MPI_Wtime();
            for( j=0; j<storms[i].size; j++ ) {
                /* Get impact energy (expressed in thousandths) */
                float energy = (float)storms[i].posval[j*2+1] * 1000;
                /* Get impact position */
                int global_position = storms[i].posval[j*2];
                energy = energy / layer_size;
                #pragma omp simd
                for( k = thread_start; k < thread_end; k++ ) {
                    /* Update the energy value for the cell */
                    update( local_layer, layer_size, k, global_position, energy );
                }
            }
            #pragma omp barrier
            //t_physics += MPI_Wtime() - t_start;

            /* 4.2. Energy relaxation between storms */
            /* 4.2.1. Copy values to the ancillary array */
            //t_start = MPI_Wtime();
            #pragma omp for
            for(k = 0; k<layer_size; k++) {
                local_layer_copy[k] = local_layer[k];
            }
            /* 4.2.2. Update local_layer using the ancillary values.
                Skip updating the first and last positions */
            #pragma omp for simd schedule(static) aligned(local_layer, local_layer_copy:64) safelen(64)
            for( k=1; k<layer_size-1; k++ ) {
                local_layer[k] = ( local_layer_copy[k-1] + local_layer_copy[k] + local_layer_copy[k+1] ) / 3.0f;
            }
            /* 4.3. Locate the maximum value in the local_layer, and its position */
            //t_relax += MPI_Wtime() - t_start;
            #pragma omp for schedule(guided,64) reduction(max_wave: max_particle)
            for( k=1; k<layer_size-1; k++ ) {
                if ( local_layer[k] > local_layer[k-1] && local_layer[k] > local_layer[k+1] ) {
                    if ( local_layer[k] > max_particle.energy ) {
                        max_particle.energy = local_layer[k];
                        max_particle.position = k;
                    }  
                }
            }
            #pragma omp single
            {
                maximum[i] = max_particle.energy;
                positions[i] = max_particle.position;
            }

        }
    }
}