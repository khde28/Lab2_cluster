#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Butterfly sum for power of 2 processes */
void butterfly_sum_power2(int my_rank, int comm_sz, double local_val, double* global_sum) {
	double temp;
	int partner;
	int distance;
    
	*global_sum = local_val;
    
	/* Butterfly pattern: distance doubles each iteration */
	for (distance = 1; distance < comm_sz; distance *= 2) {
    	partner = my_rank ^ distance;  /* XOR gives butterfly partner */
   	 
    	MPI_Sendrecv(global_sum, 1, MPI_DOUBLE, partner, 0,
                 	&temp, 1, MPI_DOUBLE, partner, 0,
                 	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
   	 
    	*global_sum += temp;
	}
}

/* Butterfly sum for any number of processes */
void butterfly_sum_general(int my_rank, int comm_sz, double local_val, double* global_sum) {
	double temp;
	int partner;
	int distance;
	int power2 = 1;
	int extra;
    
	/* Find smallest power of 2 >= comm_sz */
	while (power2 < comm_sz) {
    	power2 *= 2;
	}
    
	*global_sum = local_val;
	extra = comm_sz - power2/2;
    
	/* Handle extra processes (non-power of 2) */
	if (comm_sz != power2) {
   	 
    	if (my_rank < extra) {
        	/* First 'extra' processes send to second half */
        	partner = my_rank + power2/2;
        	if (partner < comm_sz) {
            	MPI_Send(global_sum, 1, MPI_DOUBLE, partner, 0, MPI_COMM_WORLD);
        	}
    	} else if (my_rank >= power2/2 && my_rank < comm_sz) {
        	/* Receive from first half */
        	partner = my_rank - power2/2;
        	if (partner < extra) {
            	MPI_Recv(&temp, 1, MPI_DOUBLE, partner, 0,
                    	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            	*global_sum += temp;
        	}
    	}
	}
    
	/* Standard butterfly for active processes */
	if (my_rank >= extra || comm_sz == power2) {
    	int active_rank = (my_rank >= extra) ? my_rank - extra : my_rank;
    	int active_size = power2/2;
   	 
    	for (distance = 1; distance < active_size; distance *= 2) {
        	partner = active_rank ^ distance;
        	partner += extra;  /* Adjust back to real rank */
       	 
        	if (partner < comm_sz) {
            	MPI_Sendrecv(global_sum, 1, MPI_DOUBLE, partner, 0,
                        	&temp, 1, MPI_DOUBLE, partner, 0,
                        	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            	*global_sum += temp;
        	}
    	}
	}
    
	/* Broadcast final result back to excluded processes */
	if (comm_sz != power2 && my_rank < extra) {
    	partner = my_rank + power2/2;
    	if (partner < comm_sz) {
        	MPI_Recv(global_sum, 1, MPI_DOUBLE, partner, 1,
                	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    	}
	} else if (comm_sz != power2 && my_rank >= power2/2 && my_rank < comm_sz) {
    	partner = my_rank - power2/2;
    	if (partner < extra) {
        	MPI_Send(global_sum, 1, MPI_DOUBLE, partner, 1, MPI_COMM_WORLD);
    	}
	}
}

int main(int argc, char* argv[]) {
	int my_rank, comm_sz;
	double local_val, global_sum;
	int is_power2;
    
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    
	/* Each process contributes its rank + 1 */
	local_val = my_rank + 1;
    
	/* Check if comm_sz is power of 2 */
	is_power2 = (comm_sz & (comm_sz - 1)) == 0;
    
	if (is_power2) {
    	printf("Process %d: Using power-of-2 butterfly\n", my_rank);
    	butterfly_sum_power2(my_rank, comm_sz, local_val, &global_sum);
	} else {
    	printf("Process %d: Using general butterfly\n", my_rank);
    	butterfly_sum_general(my_rank, comm_sz, local_val, &global_sum);
	}
    
	printf("Process %d: Local value = %.1f, Global sum = %.1f\n",
       	my_rank, local_val, global_sum);
    
	/* Verify result (sum from 1 to comm_sz) */
	if (my_rank == 0) {
    	double expected = (comm_sz * (comm_sz + 1)) / 2.0;
    	printf("\nExpected sum: %.1f, Computed sum: %.1f\n", expected, global_sum);
    	if (fabs(global_sum - expected) < 0.001) {
        	printf("SUCCESS: Result is correct!\n");
    	} else {
        	printf("ERROR: Result is incorrect!\n");
    	}
	}
    
	MPI_Finalize();
	return 0;
}

