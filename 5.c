#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

void Generate_matrix(double* A, int n);
void Generate_vector(double* x, int n);
void Print_matrix(double* A, int n, char* title);
void Print_vector(double* y, int n, char* title, int my_rank);
void Mat_vec_mult(double* local_A, double* x, double* local_y,
              	int n, int local_n);

int main(int argc, char* argv[]) {
	int my_rank, comm_sz;
	int n;              	/* Matrix order */
	int local_n;        	/* Columns per process */
	double* A = NULL;   	/* Full matrix (only process 0) */
	double* local_A;    	/* Local columns of matrix */
	double* x;          	/* Vector to multiply */
	double* local_y;    	/* Local partial results */
	double* y;          	/* Final result vector */
    
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    
	/* Get matrix order from user */
	if (my_rank == 0) {
    	printf("Enter the order of the matrix (n): ");
    	fflush(stdout);
    	scanf("%d", &n);
   	 
    	if (n % comm_sz != 0) {
        	printf("Error: n must be evenly divisible by comm_sz\n");
        	MPI_Abort(MPI_COMM_WORLD, 1);
    	}
	}
    
	/* Broadcast matrix order to all processes */
	MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
	local_n = n / comm_sz;
    
	/* Allocate memory */
	local_A = (double*) malloc(n * local_n * sizeof(double));
	x = (double*) malloc(n * sizeof(double));
	local_y = (double*) malloc(n * sizeof(double));
	y = (double*) malloc(n * sizeof(double));
    
	/* Process 0 reads and distributes matrix */
	if (my_rank == 0) {
    	A = (double*) malloc(n * n * sizeof(double));
    	Generate_matrix(A, n);
    	Print_matrix(A, n, "Matrix A");
   	 
    	/* Copy first block to local_A */
    	for (int i = 0; i < n; i++) {
        	for (int j = 0; j < local_n; j++) {
            	local_A[i * local_n + j] = A[i * n + j];
        	}
    	}
   	 
    	/* Send blocks to other processes */
    	for (int proc = 1; proc < comm_sz; proc++) {
        	int start_col = proc * local_n;
        	double* temp_block = (double*) malloc(n * local_n * sizeof(double));
       	 
        	/* Extract block for this process */
        	for (int i = 0; i < n; i++) {
            	for (int j = 0; j < local_n; j++) {
                	temp_block[i * local_n + j] = A[i * n + start_col + j];
            	}
        	}
       	 
        	MPI_Send(temp_block, n * local_n, MPI_DOUBLE, proc, 0, MPI_COMM_WORLD);
        	free(temp_block);
    	}
   	 
    	free(A);
	} else {
    	/* Other processes receive their block */
    	MPI_Recv(local_A, n * local_n, MPI_DOUBLE, 0, 0,
             	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	}
    
	/* Generate and broadcast vector */
	Generate_vector(x, n);
	if (my_rank == 0) {
    	Print_vector(x, n, "Vector x", 0);
	}
	MPI_Bcast(x, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
	/* Each process computes its partial result */
	Mat_vec_mult(local_A, x, local_y, n, local_n);
    
	/* Use MPI_Reduce_scatter to get final result */
	/* Each process will receive n/comm_sz elements of the result */
	int* recvcounts = (int*) malloc(comm_sz * sizeof(int));
	for (int i = 0; i < comm_sz; i++) {
    	recvcounts[i] = local_n;
	}
    
	double* local_result = (double*) malloc(local_n * sizeof(double));
	MPI_Reduce_scatter(local_y, local_result, recvcounts, MPI_DOUBLE,
                   	MPI_SUM, MPI_COMM_WORLD);
    
	/* Gather all parts of result to process 0 */
	MPI_Gather(local_result, local_n, MPI_DOUBLE,
           	y, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
	/* Print result */
	Print_vector(y, n, "Result vector y", my_rank);
    
	/* Cleanup */
	free(local_A);
	free(x);
	free(local_y);
	free(y);
	free(recvcounts);
	free(local_result);
    
	MPI_Finalize();
	return 0;
}

/* Generate matrix with A[i][j] = i + j */
void Generate_matrix(double* A, int n) {
	printf("\nGenerating matrix A[i][j] = i + j\n");
	for (int i = 0; i < n; i++) {
    	for (int j = 0; j < n; j++) {
        	A[i * n + j] = i + j;
    	}
	}
}

/* Generate vector with x[i] = i */
void Generate_vector(double* x, int n) {
	for (int i = 0; i < n; i++) {
    	x[i] = i;
	}
}

/* Print matrix (only process 0) */
void Print_matrix(double* A, int n, char* title) {
	printf("\n%s:\n", title);
	for (int i = 0; i < n; i++) {
    	for (int j = 0; j < n; j++) {
        	printf("%.0f ", A[i * n + j]);
    	}
    	printf("\n");
	}
}

/* Print vector (only process 0) */
void Print_vector(double* y, int n, char* title, int my_rank) {
	if (my_rank == 0) {
    	printf("\n%s: [", title);
    	for (int i = 0; i < n; i++) {
        	printf("%.0f", y[i]);
        	if (i < n - 1) printf(", ");
    	}
    	printf("]\n");
	}
}

/* Matrix-vector multiplication with block-column distribution */
void Mat_vec_mult(double* local_A, double* x, double* local_y,
              	int n, int local_n) {
	/* local_A is n x local_n (stored row-major) */
	/* x is n x 1 */
	/* local_y will be n x 1 (partial results) */
    
	/* Initialize local_y to zero */
	for (int i = 0; i < n; i++) {
    	local_y[i] = 0.0;
	}
    
	/* Compute partial products */
	/* Each process computes contribution from its columns */
	for (int i = 0; i < n; i++) {
    	for (int j = 0; j < local_n; j++) {
        	/* j-th local column corresponds to global column (my_rank * local_n + j) */
        	int global_j;
        	MPI_Comm_rank(MPI_COMM_WORLD, &global_j);
        	global_j = global_j * local_n + j;
       	 
        	local_y[i] += local_A[i * local_n + j] * x[global_j];
    	}
	}
}


