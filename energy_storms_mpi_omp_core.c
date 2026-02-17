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

#pragma omp declare reduction(max_wave : Particle : \
    omp_out = (omp_in.energy > omp_out.energy) ? omp_in : omp_out) \
    initializer(omp_priv = {-1.0f, -1})

int MPI_Init(int *argc, char ***argv) {
    int required = MPI_THREAD_FUNNELED;
    int provided;
    int err = PMPI_Init_thread(argc, argv, required, &provided);
    if (provided < required) {
        fprintf(stderr, "ATTENZIONE: Il thread safety level MPI richiesto è diverso da quello fornito!\n");
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    return err;
}

long long get_current_radius(float energy);
static inline void update( float *local_layer, int layer_size, int local_layer_size, int k, int local_pos, float energy  );

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the local_layer */
static inline void update( float *local_layer, int layer_size, int local_layer_size, int k, int local_pos, float energy ) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the layer */
    int distance = abs(local_pos - k);
    /* 2. Impact cell has a distance value of 1 */
    distance = distance + 1;
    /* 3. Square root of the distance */
    /* NOTE: Real world atenuation typically depends on the square of the distance.
       We use here a tailored equation that affects a much wider range of cells */
    /* 4. Compute attenuated energy */
    float atenuacion = sqrtf((float)distance);

    float energy_k = energy / atenuacion;
    /* 5. Do not add if its absolute value is lower than the threshold */
    local_layer[k] = local_layer[k] + energy_k;
}

long long get_current_radius(float energy) {
    float r = fabs(energy)/THRESHOLD;
    if (r > 46340.0f) { // sqrt(INT_MAX) = sqrt(2.147.483.647) = 46340,950001052
        r = 46340.0f; 
    } 
    long long r_square = (long long)(r*r - 1);
    return r_square;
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
    Particle* local_max_particles = (Particle *)calloc(num_storms, sizeof(Particle) );
    if (local_max_particles == NULL) {
        fprintf(stderr,"Error: Allocating the local_max_particles memory on process %d of %d\n", rank, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // calcolo dimensione degli array locali
    int local_layer_size = layer_size / size;
    int remainder = layer_size % size;
    if ( rank < (remainder) ) local_layer_size += 1;

    /* 3. Allocate memory for the local_layer and initialize to zero */
    float *restrict local_layer = NULL;
    float *restrict local_layer_copy = NULL;
    if ( posix_memalign((void**)&local_layer, 64, (local_layer_size + 2) * sizeof(float))!=0 || 
            posix_memalign((void**)&local_layer_copy, 64, (local_layer_size + 2) * sizeof(float))!=0 ) {
        fprintf(stderr,"Error: Allocating the local_layer memory on process %d of %d\n", rank, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    #pragma omp parallel for schedule(static)
    for(k = 0; k<local_layer_size+2; k++) {
        local_layer[k] = 0.0f;
        local_layer_copy[k] = 0.0f;
    }

    /* 4. Storms simulation */
    int local_start;
    if (rank < remainder) {
        local_start = rank*local_layer_size;
    } else {
        local_start = remainder*(local_layer_size + 1) + ((rank-remainder) * local_layer_size); 
    }
    int local_end = local_start + local_layer_size;

    Particle max_particle;
    double t_start, t_physics = 0, t_relax = 0, t_wait = 0;  
    // send e recv persistenti
    MPI_Request requests[4];
    MPI_Recv_init(&local_layer_copy[0], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD, &requests[0]);  
    MPI_Recv_init(&local_layer_copy[local_layer_size + 1], 1, MPI_FLOAT, rank_dx, 0, MPI_COMM_WORLD, &requests[1]);
    MPI_Send_init(&local_layer[local_layer_size], 1, MPI_FLOAT, rank_dx, 0, MPI_COMM_WORLD, &requests[2]);
    MPI_Send_init(&local_layer[1], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD, &requests[3]);

    #pragma omp parallel private(i,j,k) shared(local_layer,local_layer_copy,local_max_particles)
    {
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
                long long radius = get_current_radius(energy);
                if (global_position >= local_start - radius && global_position < local_end + radius) {
                    int local_position = global_position - local_start + 1;
                    int start_k = (local_position - radius < 1) ? 1 : local_position - radius;
                    int end_k = (local_position + radius > local_layer_size) ? local_layer_size : local_position + radius;
                    end_k+=1;
                    energy = energy / layer_size;
                    #pragma omp for simd schedule(static)
                    for( k = start_k; k < end_k; k++ ) {
                        /* Update the energy value for the cell */
                        update( local_layer, layer_size, local_layer_size, k, local_position, energy );
                    }
                }
            }
            //t_physics += MPI_Wtime() - t_start;

            /* 4.2. Energy relaxation between storms */
            /* 4.2.1. Copy values to the ancillary array */
            #pragma omp master 
            {
                // invio i valori delle celle ai bordi ai processi adiacenti
                // ricevo dal processo rank - 1
                /*mpi_err = MPI_Irecv(&local_layer_copy[0], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD, &requests[2]);
                if (mpi_err != MPI_SUCCESS) {
                    fprintf(stderr, "Error: Calling the first MPI_Irecv() function of process %d of %d \n", rank, size);
                    MPI_Abort(MPI_COMM_WORLD, 22);
                }
                // ricevo dal processo rank + 1
                mpi_err = MPI_Irecv(&local_layer_copy[local_layer_size + 1], 1, MPI_FLOAT, rank_dx, 0, MPI_COMM_WORLD, &requests[3]);
                if (mpi_err != MPI_SUCCESS) {
                    fprintf(stderr, "Error: Calling the second MPI_Irecv() function of process %d of %d \n", rank, size);
                    MPI_Abort(MPI_COMM_WORLD, 22);
                }
                // invio al processo rank + 1
                mpi_err = MPI_Isend(&local_layer[local_layer_size], 1, MPI_FLOAT, rank_dx, 0, MPI_COMM_WORLD, &requests[0]);
                if (mpi_err != MPI_SUCCESS) {
                    fprintf(stderr, "Error: Calling the first MPI_Isend() function of process %d of %d \n", rank, size);
                    MPI_Abort(MPI_COMM_WORLD, 22);
                }
                // invio al processo rank - 1
                mpi_err = MPI_Isend(&local_layer[1], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD, &requests[1]);
                if (mpi_err != MPI_SUCCESS) {
                    fprintf(stderr, "Error: Calling the second MPI_Isend() function of process %d of %d \n", rank, size);
                    MPI_Abort(MPI_COMM_WORLD, 22);
                }*/
                MPI_Startall(4,requests);
            }
            //t_start = MPI_Wtime();
            #pragma omp for
            for(k = 1; k<local_layer_size+1; k++) {
                local_layer_copy[k] = local_layer[k];
            }
            /* 4.2.2. Update local_layer using the ancillary values.
                Skip updating the first and last positions */
            int start_k = (rank == 0) ? 2 : 1;
            int end_k =  (rank == size - 1) ? local_layer_size : local_layer_size + 1;
            #pragma omp for simd schedule(static) aligned(local_layer, local_layer_copy:64) safelen(64)
            for( k=start_k+1; k<end_k-1; k++ ) {
                local_layer[k] = ( local_layer_copy[k-1] + local_layer_copy[k] + local_layer_copy[k+1] ) / 3.0f;
            }
            /* 4.3. Locate the maximum value in the local_layer, and its position */
            #pragma omp for schedule(static) reduction(max_wave: max_particle)
            for( k=start_k+1; k<end_k-1; k++ ) {
                if ( local_layer[k] > local_layer[k-1] && local_layer[k] > local_layer[k+1] ) {
                    if ( local_layer[k] > max_particle.energy ) {
                        max_particle.energy = local_layer[k];
                        max_particle.position = local_start - 1 + k;
                    }  
                }
            }
            //t_relax += MPI_Wtime() - t_start;
            #pragma omp master
            {
                //t_start = MPI_Wtime();
                mpi_err = MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
                if (mpi_err != MPI_SUCCESS) {
                    fprintf(stderr, "Error: Calling the MPI_Waitall() function of process %d of %d \n", rank, size);
                    MPI_Abort(MPI_COMM_WORLD, 22);
                }
                local_layer[start_k] = ( local_layer_copy[start_k-1] + local_layer_copy[start_k] + local_layer_copy[start_k+1] ) / 3;
                local_layer[end_k-1] = ( local_layer_copy[end_k-2] + local_layer_copy[end_k-1] + local_layer_copy[end_k] ) / 3;
                if ( local_layer[start_k] > local_layer[start_k-1] && local_layer[start_k] > local_layer[start_k+1] ) {
                    if ( local_layer[start_k] > max_particle.energy ) {
                        max_particle.energy = local_layer[start_k];
                        max_particle.position = local_start - 1 + start_k;
                    }  
                }
                if ( local_layer[end_k-1] > local_layer[end_k-2] && local_layer[end_k-1] > local_layer[end_k] ) {
                    if ( local_layer[end_k-1] > max_particle.energy ) {
                        max_particle.energy = local_layer[end_k-1];
                        max_particle.position = local_start - 1 + end_k;
                    }  
                }
                //t_wait += MPI_Wtime() - t_start;
                local_max_particles[i].energy = max_particle.energy;
                local_max_particles[i].position = max_particle.position;  
            }
            #pragma omp barrier
        }
    }
    //t_start = MPI_Wtime();
    if (size > 1) {
        if (rank == 0) {
            mpi_err = MPI_Reduce(MPI_IN_PLACE, local_max_particles, num_storms, MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
        } else {
            mpi_err = MPI_Reduce(local_max_particles, NULL, num_storms, MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
        }
        if (mpi_err != MPI_SUCCESS) {
            fprintf(stderr,"Error: Calling the MPI_Reduce() function on process %d of %d\n", rank, size);
            MPI_Abort(MPI_COMM_WORLD, 22);
        }
    }
    //double t_reduce = MPI_Wtime()-t_start;
    if (rank == 0) {
        for (i = 0; i<num_storms; i++) {
            maximum[i] = local_max_particles[i].energy;
            positions[i] = local_max_particles[i].position;
        }
    }
    /*printf("Rank %d: Physics: %f s | Copy/Relax/Max: %f s | Wait: %f s | Reduce: %f s\n", 
        rank, t_physics, t_relax, t_wait, t_reduce);*/
    free(local_layer);
    free(local_layer_copy);
    free(local_max_particles);
}