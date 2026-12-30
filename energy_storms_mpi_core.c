#include "energy_storms.h"
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    float energy;
    int position;
} Particle;

static inline void update(float *local_layer, int layer_size,
                          int local_layer_size, int k, int local_pos,
                          float energy, float *attenuations);

/* THIS FUNCTION CAN BE MODIFIED */
/* Function to update a single position of the local_layer */
static inline void update(float *local_layer, int layer_size,
                          int local_layer_size, int k, int local_pos,
                          float energy, float *attenuations) {
    /* 1. Compute the absolute value of the distance between the
        impact position and the k-th position of the layer */
    int distance = abs(local_pos - k);
    /* 2. Impact cell has a distance value of 1 */
    distance = distance + 1;
    /* 3. Square root of the distance */
    /* NOTE: Real world atenuation typically depends on the square of the
       distance. We use here a tailored equation that affects a much wider range
       of cells */
    /* 4. Compute attenuated energy */
    float atenuacion = attenuations[distance];
    float energy_k = energy / atenuacion;
    /* 5. Do not add if its absolute value is lower than the threshold */
    local_layer[k] = local_layer[k] + energy_k;
}

void core(int layer_size, int num_storms, Storm *storms, float *maximum,
              int *positions) {
    if (layer_size <= 0) {
        fprintf(stderr, "Error: layer_size must be greater than 0 \n");
        MPI_Abort(MPI_COMM_WORLD, 10);
    }
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    int mpi_errno;
    int i, j, k;
    int rank, comm_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    int rank_sx = rank - 1;
    int rank_dx = rank + 1;
    if (comm_size == 1) {
        rank_sx = MPI_PROC_NULL;
        rank_dx = MPI_PROC_NULL;
    } else if (rank == 0) {
        rank_sx = MPI_PROC_NULL;
    } else if (rank == comm_size - 1) {
        rank_dx = MPI_PROC_NULL;
    }
    Particle *local_max_particles =
        (Particle *)calloc(num_storms, sizeof(Particle));
    if (local_max_particles == NULL) {
        fprintf(stderr,
                "Error: Allocating the local_max_particles memory on process "
                "%d of %d\n",
                rank, comm_size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    /* calculate local layer size + offset */
    int local_layer_size = layer_size / comm_size;
    int remainder = layer_size % comm_size;
    if (rank < (remainder))
        local_layer_size += 1;

    int local_start;
    if (rank < remainder) {
        local_start = rank * local_layer_size;
    } else {
        local_start = remainder * (local_layer_size + 1) +
                      ((rank - remainder) * local_layer_size);
    }
    int local_end = local_start + local_layer_size;

    /* 3. Allocate memory for the local_layer and initialize to zero */
    float *restrict local_layer = NULL;
    float *restrict local_layer_copy = NULL;
    if (posix_memalign((void **)&local_layer, 64,
                       (local_layer_size + 2) * sizeof(float)) != 0 ||
        posix_memalign((void **)&local_layer_copy, 64,
                       (local_layer_size + 2) * sizeof(float)) != 0) {
        fprintf(
            stderr,
            "Error: Allocating the local_layer memory on process %d of %d\n",
            rank, comm_size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (k = 0; k < local_layer_size + 2; k++) {
        local_layer[k] = 0.0f;
        local_layer_copy[k] = 0.0f;
    }

    int max_distance = layer_size + 1;
    for (i = 0; i < num_storms; i++) {
        for (j = 0; j < storms[i].size; j++) {
            int global_position = storms[i].posval[j * 2];
            int local_position = global_position - local_start + 1;
            int dist1 = abs(local_position - 1) + 1;
            int dist2 = abs(local_position - local_layer_size) + 1;
            if (dist1 > max_distance) max_distance = dist1;
            if (dist2 > max_distance) max_distance = dist2;
        }
    }

    float *attenuations = (float *)malloc((max_distance + 1) * sizeof(float));
    if (attenuations == NULL) MPI_Abort(MPI_COMM_WORLD, 1);

    for (int d = 1; d <= max_distance; d++) {
        attenuations[d] = sqrtf((float)d);
    }

    /* 4. Storms simulation */

    Particle max_particle;
    double t_start, t_physics = 0, t_relax = 0, t_wait = 0;
    // send e recv persistenti
    MPI_Request requests[4];
    MPI_Recv_init(&local_layer_copy[0], 1, MPI_FLOAT, rank_sx, 0,
                  MPI_COMM_WORLD, &requests[0]);
    MPI_Recv_init(&local_layer_copy[local_layer_size + 1], 1, MPI_FLOAT,
                  rank_dx, 0, MPI_COMM_WORLD, &requests[1]);
    MPI_Send_init(&local_layer[local_layer_size], 1, MPI_FLOAT, rank_dx, 0,
                  MPI_COMM_WORLD, &requests[2]);
    MPI_Send_init(&local_layer[1], 1, MPI_FLOAT, rank_sx, 0, MPI_COMM_WORLD,
                  &requests[3]);
    for (i = 0; i < num_storms; i++) {
        /* 4.1. Add impacts energies to local_layer cells */
        /* For each particle */
        max_particle.energy = -1.0f;
        max_particle.position = -1;
        for (j = 0; j < storms[i].size; j++) {
            /* Get impact energy (expressed in thousandths) */
            float energy = (float)storms[i].posval[j * 2 + 1] * 1000;
            /* Get impact position */
            int global_position = storms[i].posval[j * 2];
            int local_position = global_position - local_start + 1;
            energy = energy / layer_size;
            #pragma unroll
            for (k = 1; k < local_layer_size + 1; k++) {
                /* Update the energy value for the cell */
                update(local_layer, layer_size, local_layer_size, k,
                       local_position, energy, attenuations);
            }
        }

        /* 4.2. Energy relaxation between storms */
        /* 4.2.1. Copy values to the ancillary array */
        mpi_errno = MPI_Startall(4, requests);
        if (mpi_errno != MPI_SUCCESS) {
            fprintf(stderr,
                    "Error: Calling the MPI_Waitall() function of process %d "
                    "of %d \n",
                    rank, comm_size);
            MPI_Abort(MPI_COMM_WORLD, 22);
        }
        for (k = 1; k < local_layer_size + 1; k++) {
            local_layer_copy[k] = local_layer[k];
        }
        /* 4.2.2. Update local_layer using the ancillary values.
            Skip updating the first and last positions */
        int start_k = (rank == 0) ? 2 : 1;
        int end_k =
            (rank == comm_size - 1) ? local_layer_size : local_layer_size + 1;
        for (k = start_k + 1; k < end_k - 1; k++) {
            local_layer[k] = (local_layer_copy[k - 1] + local_layer_copy[k] +
                              local_layer_copy[k + 1]) /
                             3.0f;
        }
        /* 4.3. Locate the maximum value in the local_layer, and its position */
        mpi_errno = MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
        if (mpi_errno != MPI_SUCCESS) {
            fprintf(stderr,
                    "Error: Calling the MPI_Waitall() function of process %d "
                    "of %d \n",
                    rank, comm_size);
            MPI_Abort(MPI_COMM_WORLD, 22);
        }
        local_layer[start_k] =
            (local_layer_copy[start_k - 1] + local_layer_copy[start_k] +
             local_layer_copy[start_k + 1]) /
            3;
        local_layer[end_k - 1] =
            (local_layer_copy[end_k - 2] + local_layer_copy[end_k - 1] +
             local_layer_copy[end_k]) /
            3;
        MPI_Startall(4, requests);
        for (k = start_k + 1; k < end_k - 1; k++) {
            if (local_layer[k] > local_layer[k - 1] &&
                local_layer[k] > local_layer[k + 1]) {
                if (local_layer[k] > max_particle.energy) {
                    max_particle.energy = local_layer[k];
                    max_particle.position = local_start - 1 + k;
                }
            }
        }
        MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
        local_layer[0] = local_layer_copy[0];
        local_layer[local_layer_size + 1] =
            local_layer_copy[local_layer_size + 1];
        if (local_layer[start_k] > local_layer[start_k - 1] &&
            local_layer[start_k] > local_layer[start_k + 1]) {
            if (local_layer[start_k] > max_particle.energy) {
                max_particle.energy = local_layer[start_k];
                max_particle.position = local_start - 1 + start_k;
            }
        }
        if (local_layer[end_k - 1] > local_layer[end_k - 2] &&
            local_layer[end_k - 1] > local_layer[end_k]) {
            if (local_layer[end_k - 1] > max_particle.energy) {
                max_particle.energy = local_layer[end_k - 1];
                max_particle.position = local_start - 1 + end_k - 1;
            }
        }
        local_max_particles[i].energy = max_particle.energy;
        local_max_particles[i].position = max_particle.position;
    }
    if (rank == 0) {
        mpi_errno = MPI_Reduce(MPI_IN_PLACE, local_max_particles, num_storms,
                               MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    } else {
        mpi_errno = MPI_Reduce(local_max_particles, NULL, num_storms,
                               MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    }
    if (mpi_errno != MPI_SUCCESS) {
        fprintf(stderr,
                "Error: Calling the MPI_Reduce() function on process %d of "
                "%d\n",
                rank, comm_size);
        MPI_Abort(MPI_COMM_WORLD, 22);
    }
    if (rank == 0) {
        for (i = 0; i < num_storms; i++) {
            maximum[i] = local_max_particles[i].energy;
            positions[i] = local_max_particles[i].position;
        }
    }
    free(local_layer);
    free(local_layer_copy);
    free(local_max_particles);
}