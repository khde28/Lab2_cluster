#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <time.h>
#include <math.h>

double random_double() {
    return (2.0 * rand()) / RAND_MAX - 1.0;
}

int main(int argc, char* argv[]) {
    int my_rank, comm_sz;
    long long total_tosses = 1000000; // Valor por defecto: 1 millón
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    
    srand(time(NULL) + my_rank);
    
    // Proceso 0 lee el número de lanzamientos o usa valor por defecto
    if (my_rank == 0) {
        if (argc == 2) {
            total_tosses = atoll(argv[1]);
        } else {
            printf("Usando valor por defecto: 1,000,000 lanzamientos\n");
            printf("Puedes especificar el número: %s <lanzamientos>\n", argv[0]);
        }
        
        if (total_tosses <= 0) {
            printf("Error: número de lanzamientos debe ser positivo\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        
        // Enviar a todos los otros procesos
        for (int i = 1; i < comm_sz; i++) {
            MPI_Send(&total_tosses, 1, MPI_LONG_LONG_INT, i, 0, MPI_COMM_WORLD);
        }
    } else {
        // Otros procesos reciben
        MPI_Recv(&total_tosses, 1, MPI_LONG_LONG_INT, 0, 0, 
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    
    // Calcular lanzamientos locales
    long long local_tosses = total_tosses / comm_sz;
    if (my_rank == 0) {
        local_tosses += total_tosses % comm_sz;
    }
    
    // Realizar lanzamientos Monte Carlo
    long long local_in_circle = 0;
    for (long long toss = 0; toss < local_tosses; toss++) {
        double x = random_double();
        double y = random_double();
        double distance_squared = x*x + y*y;
        
        if (distance_squared <= 1.0) {
            local_in_circle++;
        }
    }
    
    printf("Proceso %d: %lld de %lld dentro del círculo\n", 
           my_rank, local_in_circle, local_tosses);
    
    // Recolectar resultados
    if (my_rank == 0) {
        long long global_in_circle = local_in_circle;
        
        for (int i = 1; i < comm_sz; i++) {
            long long received_count;
            MPI_Recv(&received_count, 1, MPI_LONG_LONG_INT, i, 0,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            global_in_circle += received_count;
        }
        
        // Calcular estimación de π
        double pi_estimate = 4.0 * global_in_circle / (double)total_tosses;
        
        printf("\n=== RESULTADOS ===\n");
        printf("Procesos: %d\n", comm_sz);
        printf("Lanzamientos totales: %lld\n", total_tosses);
        printf("Dardos en círculo: %lld\n", global_in_circle);
        printf("Estimación de π: %.10f\n", pi_estimate);
        printf("Error: %.10f\n", fabs(pi_estimate - 3.141592653589793));
        
    } else {
        MPI_Send(&local_in_circle, 1, MPI_LONG_LONG_INT, 0, 0, MPI_COMM_WORLD);
    }
    
    MPI_Finalize();
    return 0;
}
