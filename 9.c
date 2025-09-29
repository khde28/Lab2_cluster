#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define VECTOR_SIZE 30000

void print_distribution(int *local_data, int local_size, int rank, char *dist_type) {
    printf("Process %d [%s]: has %d elements - first: ", 
           rank, dist_type, local_size);
    int show = (local_size < 5) ? local_size : 5;
    for(int i = 0; i < show; i++) {
        printf("%d ", local_data[i]);
    }
    if(local_size > 5) printf("...");
    printf("\n");
}

void block_to_cyclic(int *block_data, int block_size, int **cyclic_data, 
                     int *cyclic_size, int rank, int nprocs) {
    int global_start = 0;
    for(int i = 0; i < rank; i++) {
        global_start += VECTOR_SIZE / nprocs;
        if(i < VECTOR_SIZE % nprocs) global_start++;
    }
    
    int *send_counts = (int*)calloc(nprocs, sizeof(int));
    int *recv_counts = (int*)calloc(nprocs, sizeof(int));
    
    for(int i = 0; i < block_size; i++) {
        int global_idx = global_start + i;
        int dest = global_idx % nprocs;
        send_counts[dest]++;
    }
    
    MPI_Alltoall(send_counts, 1, MPI_INT, recv_counts, 1, MPI_INT, MPI_COMM_WORLD);
    
    int *send_displs = (int*)malloc(nprocs * sizeof(int));
    int *recv_displs = (int*)malloc(nprocs * sizeof(int));
    
    send_displs[0] = 0;
    recv_displs[0] = 0;
    for(int i = 1; i < nprocs; i++) {
        send_displs[i] = send_displs[i-1] + send_counts[i-1];
        recv_displs[i] = recv_displs[i-1] + recv_counts[i-1];
    }
    
    *cyclic_size = 0;
    for(int i = 0; i < nprocs; i++) {
        *cyclic_size += recv_counts[i];
    }
    *cyclic_data = (int*)malloc(*cyclic_size * sizeof(int));
    
    int *send_buffer = (int*)malloc(block_size * sizeof(int));
    int *current_pos = (int*)calloc(nprocs, sizeof(int));
    
    for(int i = 0; i < nprocs; i++) {
        current_pos[i] = send_displs[i];
    }
    
    for(int i = 0; i < block_size; i++) {
        int global_idx = global_start + i;
        int dest = global_idx % nprocs;
        send_buffer[current_pos[dest]++] = block_data[i];
    }
    
    MPI_Alltoallv(send_buffer, send_counts, send_displs, MPI_INT,
                  *cyclic_data, recv_counts, recv_displs, MPI_INT,
                  MPI_COMM_WORLD);
    
    free(send_buffer);
    free(current_pos);
    free(recv_counts);
    free(send_counts);
    free(send_displs);
    free(recv_displs);
}

void cyclic_to_block(int *cyclic_data, int cyclic_size, int **block_data,
                     int *block_size, int rank, int nprocs) {
    *block_size = VECTOR_SIZE / nprocs;
    if(rank < VECTOR_SIZE % nprocs) (*block_size)++;
    *block_data = (int*)malloc(*block_size * sizeof(int));
    
    int *send_counts = (int*)calloc(nprocs, sizeof(int));
    int *recv_counts = (int*)calloc(nprocs, sizeof(int));
    
    for(int i = 0; i < cyclic_size; i++) {
        int global_idx = rank + i * nprocs;
        
        int dest = 0;
        int accumulated = 0;
        for(int p = 0; p < nprocs; p++) {
            int block_size_p = VECTOR_SIZE / nprocs;
            if(p < VECTOR_SIZE % nprocs) block_size_p++;
            
            if(global_idx < accumulated + block_size_p) {
                dest = p;
                break;
            }
            accumulated += block_size_p;
        }
        send_counts[dest]++;
    }
    
    MPI_Alltoall(send_counts, 1, MPI_INT, recv_counts, 1, MPI_INT, MPI_COMM_WORLD);
    
    int *send_displs = (int*)malloc(nprocs * sizeof(int));
    int *recv_displs = (int*)malloc(nprocs * sizeof(int));
    
    send_displs[0] = 0;
    recv_displs[0] = 0;
    for(int i = 1; i < nprocs; i++) {
        send_displs[i] = send_displs[i-1] + send_counts[i-1];
        recv_displs[i] = recv_displs[i-1] + recv_counts[i-1];
    }
    
    int *send_buffer = (int*)malloc(cyclic_size * sizeof(int));
    int *current_pos = (int*)calloc(nprocs, sizeof(int));
    
    for(int i = 0; i < nprocs; i++) {
        current_pos[i] = send_displs[i];
    }
    
    for(int i = 0; i < cyclic_size; i++) {
        int global_idx = rank + i * nprocs;
        
        int dest = 0;
        int accumulated = 0;
        for(int p = 0; p < nprocs; p++) {
            int block_size_p = VECTOR_SIZE / nprocs;
            if(p < VECTOR_SIZE % nprocs) block_size_p++;
            
            if(global_idx < accumulated + block_size_p) {
                dest = p;
                break;
            }
            accumulated += block_size_p;
        }
        
        send_buffer[current_pos[dest]++] = cyclic_data[i];
    }
    
    MPI_Alltoallv(send_buffer, send_counts, send_displs, MPI_INT,
                  *block_data, recv_counts, recv_displs, MPI_INT,
                  MPI_COMM_WORLD);
    
    free(send_buffer);
    free(current_pos);
    free(recv_counts);
    free(send_counts);
    free(send_displs);
    free(recv_displs);
}

int main(int argc, char *argv[]) {
    int rank, nprocs;
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    
    if(nprocs != 3) {
        if(rank == 0) {
            printf("This program requires exactly 3 processes.\n");
            printf("Run with: mpirun -np 3 ./program\n");
        }
        MPI_Finalize();
        return 1;
    }
    
    int block_size = VECTOR_SIZE / nprocs;
    if(rank < VECTOR_SIZE % nprocs) block_size++;
    
    int *block_data = (int*)malloc(block_size * sizeof(int));
    
    int start_idx = rank * (VECTOR_SIZE / nprocs);
    if(rank < VECTOR_SIZE % nprocs) start_idx += rank;
    else start_idx += VECTOR_SIZE % nprocs;
    
    for(int i = 0; i < block_size; i++) {
        block_data[i] = start_idx + i;
    }
    
    if(rank == 0) {
        printf("\n=== DATA REDISTRIBUTION (Vector size: %d) ===\n\n", VECTOR_SIZE);
        printf("INITIAL DISTRIBUTION: BLOCK\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    print_distribution(block_data, block_size, rank, "BLOCK");
    MPI_Barrier(MPI_COMM_WORLD);
    
    if(rank == 0) printf("\n--- Redistributing from BLOCK to CYCLIC ---\n");
    
    int *cyclic_data;
    int cyclic_size;
    
    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();
    
    block_to_cyclic(block_data, block_size, &cyclic_data, &cyclic_size, rank, nprocs);
    
    MPI_Barrier(MPI_COMM_WORLD);
    double block_to_cyclic_time = MPI_Wtime() - start_time;
    
    if(rank == 0) {
        printf("Time BLOCK->CYCLIC: %.6f seconds\n\n", block_to_cyclic_time);
        printf("RESULTING DISTRIBUTION: CYCLIC\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    print_distribution(cyclic_data, cyclic_size, rank, "CYCLIC");
    MPI_Barrier(MPI_COMM_WORLD);
    
    if(rank == 0) printf("\n--- Redistributing from CYCLIC to BLOCK ---\n");
    
    int *new_block_data;
    int new_block_size;
    
    MPI_Barrier(MPI_COMM_WORLD);
    start_time = MPI_Wtime();
    
    cyclic_to_block(cyclic_data, cyclic_size, &new_block_data, &new_block_size, rank, nprocs);
    
    MPI_Barrier(MPI_COMM_WORLD);
    double cyclic_to_block_time = MPI_Wtime() - start_time;
    
    if(rank == 0) {
        printf("Time CYCLIC->BLOCK: %.6f seconds\n\n", cyclic_to_block_time);
        printf("FINAL DISTRIBUTION: BLOCK\n");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    print_distribution(new_block_data, new_block_size, rank, "BLOCK");
    
    if(rank == 0) {
        printf("\n=== TIME SUMMARY ===\n");
        printf("BLOCK -> CYCLIC: %.6f seconds\n", block_to_cyclic_time);
        printf("CYCLIC -> BLOCK: %.6f seconds\n", cyclic_to_block_time);
        printf("Difference: %.6f seconds\n", 
               fabs(block_to_cyclic_time - cyclic_to_block_time));
    }
    
    free(block_data);
    free(cyclic_data);
    free(new_block_data);
    
    MPI_Finalize();
    return 0;
}

