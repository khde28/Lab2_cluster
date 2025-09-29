#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char* argv[]) {
    int my_rank, comm_sz;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    // Cada proceso tiene un valor local
    int local_value = my_rank + 1;
    int global_sum = local_value;

    // Algoritmo de suma en árbol para cualquier número de procesos
    int step = 1;
    int active = 1;  // Indica si el proceso sigue activo

    while (step < comm_sz && active) {
        if (my_rank % (2 * step) == 0) {
            // Proceso receptor
            if (my_rank + step < comm_sz) {
                int received_data;
                MPI_Recv(&received_data, 1, MPI_INT, my_rank + step, 0, 
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                global_sum += received_data;
            }
        } else if (my_rank % (2 * step) == step) {
            // Proceso emisor
            MPI_Send(&global_sum, 1, MPI_INT, my_rank - step, 0, MPI_COMM_WORLD);
            active = 0;  // Este proceso termina su participación
        }
        step *= 2;
    }

    // El proceso 0 tiene la suma global
    if (my_rank == 0) {
        printf("Suma global calculada: %d\n", global_sum);
        printf("Suma esperada: %d\n", (comm_sz * (comm_sz + 1)) / 2);
        
        // Opcional: distribuir el resultado a todos los procesos
        for (int i = 1; i < comm_sz; i++) {
            MPI_Send(&global_sum, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
        }
    } else if (active) {
        // Procesos que no son 0 y siguen activos reciben el resultado
        MPI_Recv(&global_sum, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // Todos los procesos conocen la suma global
    printf("Proceso %d: suma global = %d\n", my_rank, global_sum);

    MPI_Finalize();
    return 0;
}
