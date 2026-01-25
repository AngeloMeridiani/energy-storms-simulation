#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include "energy_storms.h"

typedef struct {
    float energy;
    int position;
} Particle;

int compare_particles(const void* a, const void* b);
int get_current_radius(float energy,int layer_size);

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the local_layer */
static void update( float *local_layer, int layer_size, int k, int local_pos, float energy ) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the layer */
    int distance = local_pos - k;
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
    // #pragma omp atomic 
        local_layer[k] = local_layer[k] + energy_k;
}

int get_current_radius(float energy,int layer_size) {
    float r = fabs(energy)/THRESHOLD;
    if (r > 46340.0f) { // sqrt(INT_MAX) = sqrt(2.147.483.647) = 46340,950001052
        r = 46340.0f; 
    } 
    int r_square = ( (int)(r*r - 1) < layer_size) ? (int)(r*r - 1) : layer_size;
    return r_square;
}

int compare_particles(const void* a, const void* b) {
    Particle* p1 = (Particle *)a;
    Particle* p2 = (Particle *)b;

    if (p1->position < p2->position) return -1;
    if (p1->position > p2->position) return 1;
    if (p1->energy < p2->energy) return -1;
    if (p1->energy > p2->energy) return 1;
    return 0;
}

void core( int layer_size, int num_storms, Storm *storms, float *maximum, int *positions) {
    if (layer_size <= 0) {
        fprintf(stderr, "Error: layer_size must be greater than 0 \n");
        MPI_Abort(MPI_COMM_WORLD, 10);
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    int mpi_err;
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

    Particle* local_max_particles = (Particle *)malloc(sizeof(Particle) * num_storms);
    if (local_max_particles == NULL) {
        fprintf(stderr,"Error: Allocating the local_max_particles memory on process %d of %d\n", rank, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for ( k = 0; k < num_storms; k++ ) {
        local_max_particles[k].energy = -1.0f;
        local_max_particles[k].position = -1;
    }

    // calcolo dimensione degli array locali
    int local_layer_size = layer_size / size;
    int remainder = layer_size % size;
    if ( rank < (remainder) ) local_layer_size += 1;

    /* 3. Allocate memory for the local_layer and initialize to zero */
    float *local_layer = (float *)malloc( sizeof(float) * ( local_layer_size + 2 ) );
    float *local_layer_copy = (float *)malloc( sizeof(float) * ( local_layer_size + 2 ) );
    if ( local_layer == NULL || local_layer_copy == NULL ) {
        fprintf(stderr,"Error: Allocating the local_layer memory on process %d of %d\n", rank, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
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
    //Particle* sorted_particles = NULL;

    Particle max_particle;
    #pragma omp declare reduction(max_wave : Particle : \
        omp_out = (omp_in.energy > omp_out.energy) ? omp_in : omp_out) \
        initializer(omp_priv = {-1.0f, -1})
    
    #pragma omp parallel private(i,j,k)
    {
        //int num_threads = omp_get_num_threads();
        //int thread_id = omp_get_thread_num();
        for( i=0; i<num_storms; i++ ) {
            /* 4.1. Add impacts energies to local_layer cells */
            /* For each particle */
            #pragma omp single nowait
            {
                max_particle.energy = -1.0f;
                max_particle.position = -1;
                //sorted_particles = (Particle *)malloc(sizeof(Particle) * storms[i].size);
            }
            /*
            #pragma omp for
            for ( int p = 0; p<storms[i].size; p++) {
                sorted_particles[p].energy = (float)storms[i].posval[p*2+1] * 1000;
                sorted_particles[p].position = storms[i].posval[p*2];
            }
            #pragma omp single 
            {
                qsort(sorted_particles, storms[i].size, sizeof(Particle), compare_particles);
            }*/
            for( j=0; j<storms[i].size; j++ ) {
                /* Get impact energy (expressed in thousandths) */
                float energy = /*(float)sorted_particles[j].energy;*/ (float)storms[i].posval[j*2+1] * 1000;
                /* Get impact position */
                int global_position = /*sorted_particles[j].position;*/ storms[i].posval[j*2];
                int radius = get_current_radius(energy,layer_size);
                if (global_position >= local_start - radius && global_position < local_end + radius) {
                    int local_position = global_position - local_start + 1;
                    int start_k = (local_position - radius < 1) ? 1 : local_position - radius;
                    int end_k = (local_position + radius > local_layer_size) ? local_layer_size : local_position + radius;
                    #pragma omp for schedule(guided,32)
                    for( k = start_k; k <= end_k; k++ ) {
                        /* Update the energy value for the cell */
                        update( local_layer, layer_size, k, local_position, energy );
                    }
                }
            }
            /* 4.2. Energy relaxation between storms */
            /* 4.2.1. Copy values to the ancillary array */
            #pragma omp for
            for( k=1; k<local_layer_size + 1; k++ ) {
                local_layer_copy[k] = local_layer[k];
            }
            #pragma omp master 
            {
                // invio i valori delle celle ai bordi ai processi adiacenti
                // invio al processo rank + 1 e ricevo dal processo rank - 1
                mpi_err = MPI_Sendrecv( /*SEND*/ &local_layer[local_layer_size], 1, MPI_FLOAT, rank_dx, 0, 
                    /*RECV*/ &local_layer_copy[0], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (mpi_err != MPI_SUCCESS) {
                    fprintf(stderr, "Error: Calling the first MPI_Sendrecv() function of process %d of %d \n", rank, size);
                    MPI_Abort(MPI_COMM_WORLD, 22);
                }
                // invio al processo rank - 1 e ricevo dal processo rank + 1
                mpi_err = MPI_Sendrecv( /*SEND*/ &local_layer[1], 1, MPI_FLOAT, rank_sx, 0, 
                    /*RECV*/ &local_layer_copy[local_layer_size + 1], 1, MPI_FLOAT, rank_dx, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (mpi_err != MPI_SUCCESS) {
                    fprintf(stderr, "Error: Calling the second MPI_Sendrecv() function of process %d of %d \n", rank, size);
                    MPI_Abort(MPI_COMM_WORLD, 22);
                }
                //sorted_particles = NULL;
            }
            #pragma omp barrier
            /* 4.2.2. Update local_layer using the ancillary values.
                    Skip updating the first and last positions */
            int start_k = (rank == 0) ? 2 : 1;
            int end_k = (rank == size-1) ? local_layer_size - 1 : local_layer_size;
            #pragma omp for simd
            for( k=start_k; k<=end_k; k++ ) {
                local_layer[k] = ( local_layer_copy[k-1] + local_layer_copy[k] + local_layer_copy[k+1] ) / 3;
            }
            /* 4.3. Locate the maximum value in the local_layer, and its position */
            #pragma omp for schedule(guided,32)  \
               reduction(max_wave: max_particle)
            for( k=1; k<end_k; k++ ) {
                if ( local_layer[k] > local_layer[k-1] && local_layer[k] > local_layer[k+1] ) {
                    if ( local_layer[k] > max_particle.energy ) {
                        max_particle.energy = local_layer[k];
                        max_particle.position = local_start - 1 + k;
                    }
                }
                
            }
            #pragma omp single nowait
            {
                local_max_particles[i].energy = max_particle.energy;
                local_max_particles[i].position = max_particle.position;  
            }
            if (i == num_storms - 1) {
                #pragma omp barrier
            }
        }
    }
    Particle* global_max_particles = NULL;
    if (rank == 0) {
        global_max_particles = (Particle *)malloc(sizeof(Particle) * num_storms);
        if (global_max_particles == NULL) {
            fprintf(stderr,"Error: Allocating the global_max_particles memory on process %d of %d\n", rank, size);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    mpi_err = MPI_Reduce(local_max_particles, global_max_particles, num_storms, MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    if (mpi_err != MPI_SUCCESS) {
        fprintf(stderr,"Error: Calling the second MPI_Sendrecv() function on process %d of %d\n", rank, size);
        MPI_Abort(MPI_COMM_WORLD, 22);
    }
    if (rank == 0) {
        for (i = 0; i<num_storms; i++) {
            maximum[i] = global_max_particles[i].energy;
            positions[i] = global_max_particles[i].position;
        }
        free(global_max_particles);
    }
    //free(sorted_particles);
    free(local_layer);
    free(local_layer_copy);
    free(local_max_particles);
}