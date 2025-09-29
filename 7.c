#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define ITERATIONS 100000
#define MESSAGE_SIZE 1

void test_pairwise_pingpong(int rank, int comm_sz) {
    int message = 42;
    MPI_Status status;
    
    if(rank == 0) {
        printf("\n=== TEST 1: PAIRWISE PING-PONG ===\n");
        printf("Process 0 does ping-pong with each other process\n\n");
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    if(rank == 0) {
        for(int partner = 1; partner < comm_sz; partner++) {
            clock_t clock_start = clock();
            double mpi_start = MPI_Wtime();
            
            for(int i = 0; i < ITERATIONS; i++) {
                MPI_Send(&message, MESSAGE_SIZE, MPI_INT, partner, 0, MPI_COMM_WORLD);
                MPI_Recv(&message, MESSAGE_SIZE, MPI_INT, partner, 0, MPI_COMM_WORLD, &status);
            }
            
            clock_t clock_end = clock();
            double mpi_end = MPI_Wtime();
            
            double clock_time = ((double)(clock_end - clock_start)) / CLOCKS_PER_SEC;
            double mpi_time = mpi_end - mpi_start;
            
            printf("P0 <-> P%d:\n", partner);
            printf("  clock():     %.9f sec (%.9f per ping-pong)\n", 
                   clock_time, clock_time/ITERATIONS);
            printf("  MPI_Wtime(): %.9f sec (%.9f per ping-pong)\n", 
                   mpi_time, mpi_time/ITERATIONS);
            printf("  clock() nonzero: %s\n\n", (clock_time > 0.0) ? "YES" : "NO");
        }
    } else {
        clock_t clock_start = clock();
        double mpi_start = MPI_Wtime();
        
        for(int i = 0; i < ITERATIONS; i++) {
            MPI_Recv(&message, MESSAGE_SIZE, MPI_INT, 0, 0, MPI_COMM_WORLD, &status);
            MPI_Send(&message, MESSAGE_SIZE, MPI_INT, 0, 0, MPI_COMM_WORLD);
        }
        
        clock_t clock_end = clock();
        double mpi_end = MPI_Wtime();
        
        double clock_time = ((double)(clock_end - clock_start)) / CLOCKS_PER_SEC;
        double mpi_time = mpi_end - mpi_start;
        
        printf("P%d local timing: clock()=%.9f, MPI_Wtime()=%.9f\n", 
               rank, clock_time, mpi_time);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
}

void test_ring_communication(int rank, int comm_sz) {
    int message = 42;
    MPI_Status status;
    
    if(rank == 0) {
        printf("\n=== TEST 2: RING COMMUNICATION ===\n");
        printf("Message travels in a ring: P0 -> P1 -> P2 -> P0\n\n");
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    int next = (rank + 1) % comm_sz;
    int prev = (rank - 1 + comm_sz) % comm_sz;
    
    clock_t clock_start = clock();
    double mpi_start = MPI_Wtime();
    
    for(int i = 0; i < ITERATIONS; i++) {
        if(rank % 2 == 0) {
            MPI_Send(&message, MESSAGE_SIZE, MPI_INT, next, 0, MPI_COMM_WORLD);
            MPI_Recv(&message, MESSAGE_SIZE, MPI_INT, prev, 0, MPI_COMM_WORLD, &status);
        } else {
            MPI_Recv(&message, MESSAGE_SIZE, MPI_INT, prev, 0, MPI_COMM_WORLD, &status);
            MPI_Send(&message, MESSAGE_SIZE, MPI_INT, next, 0, MPI_COMM_WORLD);
        }
    }
    
    clock_t clock_end = clock();
    double mpi_end = MPI_Wtime();
    
    double clock_time = ((double)(clock_end - clock_start)) / CLOCKS_PER_SEC;
    double mpi_time = mpi_end - mpi_start;
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    for(int p = 0; p < comm_sz; p++) {
        if(rank == p) {
            printf("P%d: clock()=%.9f, MPI_Wtime()=%.9f (%.9f per round-trip)\n",
                   rank, clock_time, mpi_time, mpi_time/ITERATIONS);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
}

void test_all_to_all_pingpong(int rank, int comm_sz) {
    int message = 42;
    MPI_Status status;
    
    if(rank == 0) {
        printf("\n=== TEST 3: ALL-TO-ALL PING-PONG ===\n");
        printf("Each process ping-pongs with every other process simultaneously\n\n");
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    clock_t clock_start = clock();
    double mpi_start = MPI_Wtime();
    
    for(int iter = 0; iter < ITERATIONS; iter++) {
        for(int partner = 0; partner < comm_sz; partner++) {
            if(partner != rank) {
                if(rank < partner) {
                    MPI_Send(&message, MESSAGE_SIZE, MPI_INT, partner, 0, MPI_COMM_WORLD);
                    MPI_Recv(&message, MESSAGE_SIZE, MPI_INT, partner, 0, MPI_COMM_WORLD, &status);
                } else {
                    MPI_Recv(&message, MESSAGE_SIZE, MPI_INT, partner, 0, MPI_COMM_WORLD, &status);
                    MPI_Send(&message, MESSAGE_SIZE, MPI_INT, partner, 0, MPI_COMM_WORLD);
                }
            }
        }
    }
    
    clock_t clock_end = clock();
    double mpi_end = MPI_Wtime();
    
    double clock_time = ((double)(clock_end - clock_start)) / CLOCKS_PER_SEC;
    double mpi_time = mpi_end - mpi_start;
    
    int total_pingpongs = ITERATIONS * (comm_sz - 1);
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    for(int p = 0; p < comm_sz; p++) {
        if(rank == p) {
            printf("P%d: clock()=%.9f, MPI_Wtime()=%.9f (%.9f per ping-pong)\n",
                   rank, clock_time, mpi_time, mpi_time/total_pingpongs);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
}

int main(int argc, char *argv[]) {
    int rank, comm_sz;
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    
    if(rank == 0) {
        printf("\n=== MULTI-PROCESS PING-PONG TIMING ===\n");
        printf("Number of processes: %d\n", comm_sz);
        printf("Iterations per test: %d\n", ITERATIONS);
        printf("Message size: %d int(s)\n", MESSAGE_SIZE);
    }
    
    test_pairwise_pingpong(rank, comm_sz);
    
    test_ring_communication(rank, comm_sz);
    
    test_all_to_all_pingpong(rank, comm_sz);
    
    if(rank == 0) {
        printf("\n=== SUMMARY ===\n");
        printf("1. Pairwise: Measures direct communication cost between pairs\n");
        printf("2. Ring: Measures multi-hop latency through all processes\n");
        printf("3. All-to-all: Measures network congestion under heavy load\n\n");
        printf("OBSERVATION: clock() typically shows much less time than MPI_Wtime()\n");
        printf("because processes are blocked waiting for messages (not using CPU)\n");
    }
    
    MPI_Finalize();
    return 0;
}

