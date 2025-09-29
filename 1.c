#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

void Read_data(float* data, int* n, float* min_meas, float* max_meas,
           	int* bin_count, int my_rank);
void Generate_bins(float min_meas, float max_meas, int bin_count,
               	float* bin_maxes);
int Find_bin(float value, float* bin_maxes, int bin_count,
         	float min_meas, float max_meas);
void Print_histogram(int* bin_counts, int bin_count, float min_meas,
                 	float max_meas);

int main(int argc, char* argv[]) {
	int my_rank, comm_sz;
	int n;                  	/* Total number of data points */
	int local_n;            	/* Data points per process */
	int bin_count;          	/* Number of bins */
	float min_meas, max_meas;   /* Range of measurements */
    
	float* data = NULL;     	/* All data (process 0 only) */
	float* local_data;      	/* Local data for each process */
	float* bin_maxes;       	/* Maximum value for each bin */
	int* local_bin_counts;  	/* Local histogram counts */
	int* bin_counts = NULL; 	/* Global histogram counts */
    
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    
	/* Process 0 reads input data */
	Read_data(data, &n, &min_meas, &max_meas, &bin_count, my_rank);
    
	/* Broadcast parameters to all processes */
	MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
	MPI_Bcast(&min_meas, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
	MPI_Bcast(&max_meas, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
	MPI_Bcast(&bin_count, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
	/* Calculate local data size */
	local_n = n / comm_sz;
    
	/* Allocate memory for local data and bins */
	local_data = (float*) malloc(local_n * sizeof(float));
	bin_maxes = (float*) malloc(bin_count * sizeof(float));
	local_bin_counts = (int*) calloc(bin_count, sizeof(int));
    
	/* Process 0 allocates and reads data */
	if (my_rank == 0) {
    	data = (float*) malloc(n * sizeof(float));
   	 
    	/* Hardcoded data from the problem */
    	float input_data[] = {1.3, 2.9, 0.4, 0.3, 1.3, 4.4, 1.7, 0.4,
                         	3.2, 0.3, 4.9, 2.4, 3.1, 4.4, 3.9, 0.4,
                         	4.2, 4.5, 4.9, 0.9};
   	 
    	for (int i = 0; i < n; i++) {
        	data[i] = input_data[i];
    	}
   	 
    	printf("Process 0: Read %d data points\n", n);
    	printf("Range: [%.1f, %.1f]\n", min_meas, max_meas);
    	printf("Number of bins: %d\n\n", bin_count);
	}
    
	/* Distribute data among processes using MPI_Scatter */
	MPI_Scatter(data, local_n, MPI_FLOAT,
            	local_data, local_n, MPI_FLOAT,
            	0, MPI_COMM_WORLD);
    
	printf("Process %d: Received %d data points\n", my_rank, local_n);
    
	/* Generate bin boundaries */
	Generate_bins(min_meas, max_meas, bin_count, bin_maxes);
    
	/* Count data points in each bin locally */
	for (int i = 0; i < local_n; i++) {
    	int bin = Find_bin(local_data[i], bin_maxes, bin_count,
                      	min_meas, max_meas);
    	if (bin >= 0 && bin < bin_count) {
        	local_bin_counts[bin]++;
    	}
	}
    
	printf("Process %d: Computed local histogram\n", my_rank);
    
	/* Reduce all local histograms to process 0 */
	if (my_rank == 0) {
    	bin_counts = (int*) malloc(bin_count * sizeof(int));
	}
    
	MPI_Reduce(local_bin_counts, bin_counts, bin_count, MPI_INT,
           	MPI_SUM, 0, MPI_COMM_WORLD);
    
	/* Process 0 prints the histogram */
	if (my_rank == 0) {
    	printf("\n");
    	Print_histogram(bin_counts, bin_count, min_meas, max_meas);
    	free(bin_counts);
    	free(data);
	}
    
	/* Cleanup */
	free(local_data);
	free(bin_maxes);
	free(local_bin_counts);
    
	MPI_Finalize();
	return 0;
}

/* Read data parameters (process 0 only) */
void Read_data(float* data, int* n, float* min_meas, float* max_meas,
           	int* bin_count, int my_rank) {
	if (my_rank == 0) {
    	*n = 20;        	/* Number of data points */
    	*min_meas = 0.0;	/* Minimum measurement */
    	*max_meas = 5.0;	/* Maximum measurement */
    	*bin_count = 5; 	/* Number of bins */
	}
}

/* Generate bin boundaries */
void Generate_bins(float min_meas, float max_meas, int bin_count,
               	float* bin_maxes) {
	float bin_width = (max_meas - min_meas) / bin_count;
    
	for (int i = 0; i < bin_count; i++) {
    	bin_maxes[i] = min_meas + (i + 1) * bin_width;
	}
}

/* Find which bin a value belongs to */
int Find_bin(float value, float* bin_maxes, int bin_count,
         	float min_meas, float max_meas) {
	/* Handle edge cases */
	if (value < min_meas || value > max_meas) {
    	return -1;  /* Out of range */
	}
    
	/* Linear search for the appropriate bin */
	for (int i = 0; i < bin_count; i++) {
    	if (value <= bin_maxes[i]) {
        	return i;
    	}
	}
    
	/* Should not reach here if value <= max_meas */
	return bin_count - 1;
}

/* Print histogram (process 0 only) */
void Print_histogram(int* bin_counts, int bin_count, float min_meas,
                 	float max_meas) {
	float bin_width = (max_meas - min_meas) / bin_count;
    
	printf("========================================\n");
	printf("       	HISTOGRAM RESULTS\n");
	printf("========================================\n\n");
    
	for (int i = 0; i < bin_count; i++) {
    	float bin_min = min_meas + i * bin_width;
    	float bin_max = bin_min + bin_width;
   	 
    	printf("Bin %d [%.1f, %.1f): %2d | ", i, bin_min, bin_max, bin_counts[i]);
   	 
    	/* Print bar graph */
    	for (int j = 0; j < bin_counts[i]; j++) {
        	printf("*");
    	}
    	printf("\n");
	}
    
	printf("\n========================================\n");
    
	/* Print data summary */
	int total = 0;
	for (int i = 0; i < bin_count; i++) {
    	total += bin_counts[i];
	}
	printf("Total data points: %d\n", total);
	printf("========================================\n");
}

