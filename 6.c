#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

void Generate_matrix(double* A, int n);
void Generate_vector(double* x, int n);
void Print_matrix(double* A, int n, char* title);
void Print_vector(double* y, int n, char* title);
void Get_grid_coords(int my_rank, int grid_size, int* my_row, int* my_col);
int Get_rank(int row, int col, int grid_size);

int main(int argc, char* argv[]) {
	int my_rank, comm_sz;
	int n;                  	/* Matrix order */
	int grid_size;          	/* sqrt(comm_sz) */
	int block_size;         	/* n / grid_size */
	int my_grid_row, my_grid_col;
    
	double* A = NULL;       	/* Full matrix (only process 0) */
	double* local_A;        	/* Local submatrix */
	double* local_x;        	/* Local part of vector */
	double* x_full = NULL;  	/* Full vector for diagonal processes */
	double* local_y;        	/* Local partial results */
	double* y = NULL;       	/* Final result vector */
    
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    
	/* Check if comm_sz is a perfect square */
	grid_size = (int)sqrt((double)comm_sz);
	if (grid_size * grid_size != comm_sz) {
    	if (my_rank == 0) {
        	printf("Error: comm_sz must be a perfect square\n");
    	}
    	MPI_Finalize();
    	return 1;
	}
    
	/* Get matrix order from user */
	if (my_rank == 0) {
    	printf("Enter the order of the matrix (n): ");
    	fflush(stdout);
    	scanf("%d", &n);
   	 
    	if (n % grid_size != 0) {
        	printf("Error: n must be evenly divisible by sqrt(comm_sz) = %d\n", grid_size);
        	MPI_Abort(MPI_COMM_WORLD, 1);
    	}
	}
    
	/* Broadcast matrix order to all processes */
	MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
	block_size = n / grid_size;
    
	/* Get my position in the grid */
	Get_grid_coords(my_rank, grid_size, &my_grid_row, &my_grid_col);
    
	if (my_rank == 0) {
    	printf("\nGrid configuration: %d x %d processes\n", grid_size, grid_size);
    	printf("Block size: %d x %d\n\n", block_size, block_size);
	}
    
	printf("Process %d: Grid position (%d, %d)\n", my_rank, my_grid_row, my_grid_col);
    
	/* Allocate memory */
	local_A = (double*) malloc(block_size * block_size * sizeof(double));
	local_x = (double*) malloc(block_size * sizeof(double));
	local_y = (double*) malloc(block_size * sizeof(double));
    
	/* Diagonal processes need full vector */
	if (my_grid_row == my_grid_col) {
    	x_full = (double*) malloc(n * sizeof(double));
	}
    
	/* Process 0 generates and distributes matrix */
	if (my_rank == 0) {
    	A = (double*) malloc(n * n * sizeof(double));
    	Generate_matrix(A, n);
    	Print_matrix(A, n, "Matrix A");
   	 
    	/* Distribute submatrices to all processes */
    	for (int proc = 0; proc < comm_sz; proc++) {
        	int proc_row, proc_col;
        	Get_grid_coords(proc, grid_size, &proc_row, &proc_col);
       	 
        	double* submatrix = (double*) malloc(block_size * block_size * sizeof(double));
       	 
        	/* Extract submatrix for this process */
        	int start_row = proc_row * block_size;
        	int start_col = proc_col * block_size;
       	 
        	for (int i = 0; i < block_size; i++) {
            	for (int j = 0; j < block_size; j++) {
                	submatrix[i * block_size + j] =
                    	A[(start_row + i) * n + (start_col + j)];
            	}
        	}
       	 
        	if (proc == 0) {
            	/* Copy to local_A */
            	for (int i = 0; i < block_size * block_size; i++) {
                	local_A[i] = submatrix[i];
            	}
        	} else {
            	MPI_Send(submatrix, block_size * block_size, MPI_DOUBLE,
                    	proc, 0, MPI_COMM_WORLD);
        	}
       	 
        	printf("Process 0: Sent submatrix [%d:%d, %d:%d] to process %d\n",
               	start_row, start_row + block_size - 1,
               	start_col, start_col + block_size - 1, proc);
       	 
        	free(submatrix);
    	}
   	 
    	free(A);
   	 
    	/* Generate and distribute vector to diagonal processes */
    	x_full = (double*) malloc(n * sizeof(double));
    	Generate_vector(x_full, n);
    	Print_vector(x_full, n, "Vector x");
   	 
    	/* Send full vector to diagonal processes */
    	for (int diag = 1; diag < grid_size; diag++) {
        	int diag_rank = Get_rank(diag, diag, grid_size);
        	MPI_Send(x_full, n, MPI_DOUBLE, diag_rank, 1, MPI_COMM_WORLD);
    	}
   	 
	} else {
    	/* Receive submatrix */
    	MPI_Recv(local_A, block_size * block_size, MPI_DOUBLE, 0, 0,
            	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
   	 
    	/* Diagonal processes receive full vector */
    	if (my_grid_row == my_grid_col) {
        	MPI_Recv(x_full, n, MPI_DOUBLE, 0, 1,
                	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    	}
	}
    
	MPI_Barrier(MPI_COMM_WORLD);
    
	/* Diagonal processes scatter their part of vector to their row */
	if (my_grid_row == my_grid_col) {
    	/* I'm a diagonal process - scatter to my row */
    	for (int col = 0; col < grid_size; col++) {
        	int dest_rank = Get_rank(my_grid_row, col, grid_size);
        	int start_idx = col * block_size;
       	 
        	if (dest_rank == my_rank) {
            	/* Copy to my local_x */
            	for (int i = 0; i < block_size; i++) {
                	local_x[i] = x_full[start_idx + i];
            	}
        	} else {
            	MPI_Send(&x_full[start_idx], block_size, MPI_DOUBLE,
                    	dest_rank, 2, MPI_COMM_WORLD);
        	}
    	}
	} else {
    	/* Non-diagonal process - receive from diagonal of my row */
    	int diag_rank = Get_rank(my_grid_row, my_grid_row, grid_size);
    	MPI_Recv(local_x, block_size, MPI_DOUBLE, diag_rank, 2,
            	MPI_COMM_WORLD, MPI_STATUS_IGNORE);
	}
    
	printf("Process %d: Computing local matrix-vector product\n", my_rank);
    
	/* Compute local matrix-vector product: local_y = local_A * local_x */
	for (int i = 0; i < block_size; i++) {
    	local_y[i] = 0.0;
    	for (int j = 0; j < block_size; j++) {
        	local_y[i] += local_A[i * block_size + j] * local_x[j];
    	}
	}
    
	/* Sum results within each column of processes */
	/* Use MPI_Reduce to sum along columns */
	double* column_result = NULL;
	if (my_grid_col == 0) {
    	column_result = (double*) malloc(block_size * sizeof(double));
	}
    
	/* Create a communicator for each column */
	MPI_Comm col_comm;
	MPI_Comm_split(MPI_COMM_WORLD, my_grid_col, my_grid_row, &col_comm);
    
	/* Reduce within column, result goes to column leader (row 0) */
	if (my_grid_col == 0) {
    	MPI_Reduce(local_y, column_result, block_size, MPI_DOUBLE,
              	MPI_SUM, 0, col_comm);
	} else {
    	MPI_Reduce(local_y, NULL, block_size, MPI_DOUBLE,
              	MPI_SUM, 0, col_comm);
	}
    
	MPI_Comm_free(&col_comm);
    
	/* Gather final result at process 0 */
	/* Only processes in column 0 participate in gather */
	if (my_grid_col == 0) {
    	if (my_rank == 0) {
        	y = (double*) malloc(n * sizeof(double));
    	}
   	 
    	/* Create communicator for column 0 processes */
    	MPI_Comm col0_comm;
    	MPI_Comm_split(MPI_COMM_WORLD, (my_grid_col == 0 ? 0 : MPI_UNDEFINED),
                  	my_grid_row, &col0_comm);
   	 
    	if (col0_comm != MPI_COMM_NULL) {
        	MPI_Gather(column_result, block_size, MPI_DOUBLE,
                  	y, block_size, MPI_DOUBLE, 0, col0_comm);
        	MPI_Comm_free(&col0_comm);
    	}
	}
    
	/* Print result */
	if (my_rank == 0) {
    	printf("\nAll processes completed their work!\n");
    	Print_vector(y, n, "Result vector y");
    	free(y);
	}
    
	/* Cleanup */
	free(local_A);
	free(local_x);
	free(local_y);
	if (x_full) free(x_full);
	if (column_result) free(column_result);
    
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

/* Print matrix */
void Print_matrix(double* A, int n, char* title) {
	printf("\n%s:\n", title);
	for (int i = 0; i < n; i++) {
    	for (int j = 0; j < n; j++) {
        	printf("%.0f ", A[i * n + j]);
    	}
    	printf("\n");
	}
}

/* Print vector */
void Print_vector(double* y, int n, char* title) {
	printf("\n%s: [", title);
	for (int i = 0; i < n; i++) {
    	printf("%.0f", y[i]);
    	if (i < n - 1) printf(", ");
	}
	printf("]\n");
}

/* Get grid coordinates from rank */
void Get_grid_coords(int my_rank, int grid_size, int* my_row, int* my_col) {
	*my_row = my_rank / grid_size;
	*my_col = my_rank % grid_size;
}

/* Get rank from grid coordinates */
int Get_rank(int row, int col, int grid_size) {
	return row * grid_size + col;
}


