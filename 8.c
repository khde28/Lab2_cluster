#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void imprimir_arreglo(int *arreglo, int tamano, int rango, char *etiqueta) {
    printf("Proceso %d %s: ", rango, etiqueta);
    int mostrar = (tamano < 20) ? tamano : 20;
    for(int i = 0; i < mostrar; i++) {
        printf("%d ", arreglo[i]);
    }
    if(tamano > 20) printf("...");
    printf("\n");
}

int comparar_enteros(const void *a, const void *b) {
    return (*(int*)a - *(int*)b);
}

int* mezclar(int *arreglo1, int tamano1, int *arreglo2, int tamano2) {
    int *resultado = (int*)malloc((tamano1 + tamano2) * sizeof(int));
    int i = 0, j = 0, k = 0;
    
    while(i < tamano1 && j < tamano2) {
        if(arreglo1[i] <= arreglo2[j]) {
            resultado[k++] = arreglo1[i++];
        } else {
            resultado[k++] = arreglo2[j++];
        }
    }
    
    while(i < tamano1) {
        resultado[k++] = arreglo1[i++];
    }
    
    while(j < tamano2) {
        resultado[k++] = arreglo2[j++];
    }
    
    return resultado;
}

int main(int argc, char *argv[]) {
    int rango, comm_sz;
    int n, n_local;
    int *arreglo_local = NULL;
    int *arreglo_mezclado = NULL;
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rango);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    
    if(rango == 0) {
        printf("Ingrese el numero total de elementos (n): ");
        fflush(stdout);
        scanf("%d", &n);
        
        if(n % comm_sz != 0) {
            printf("Advertencia: n=%d no es divisible por comm_sz=%d\n", n, comm_sz);
            printf("Usando n=%d en su lugar\n", (n/comm_sz) * comm_sz);
            n = (n / comm_sz) * comm_sz;
        }
    }
    
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    n_local = n / comm_sz;
    arreglo_local = (int*)malloc(n_local * sizeof(int));
    
    srand(time(NULL) + rango);
    for(int i = 0; i < n_local; i++) {
        arreglo_local[i] = rand() % 1000;
    }
    
    if(rango == 0) {
        printf("\n=== ORDENAMIENTO PARALELO POR MEZCLA ===\n");
        printf("Elementos totales: %d\n", n);
        printf("Elementos por proceso: %d\n", n_local);
        printf("Numero de procesos: %d\n\n", comm_sz);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    if(rango == 0) printf("--- Arreglos locales iniciales sin ordenar ---\n");
    MPI_Barrier(MPI_COMM_WORLD);
    for(int i = 0; i < comm_sz; i++) {
        if(rango == i) {
            imprimir_arreglo(arreglo_local, n_local, rango, "(sin ordenar)");
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    
    qsort(arreglo_local, n_local, sizeof(int), comparar_enteros);
    
    MPI_Barrier(MPI_COMM_WORLD);
    if(rango == 0) printf("\n--- Despues del ordenamiento local ---\n");
    MPI_Barrier(MPI_COMM_WORLD);
    for(int i = 0; i < comm_sz; i++) {
        if(rango == i) {
            imprimir_arreglo(arreglo_local, n_local, rango, "(ordenado)");
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    
    double tiempo_inicio = MPI_Wtime();
    
    int tamano_actual = n_local;
    arreglo_mezclado = arreglo_local;
    
    for(int paso = 1; paso < comm_sz; paso *= 2) {
        if(rango % (2 * paso) == 0) {
            int companero = rango + paso;
            
            if(companero < comm_sz) {
                int tamano_recibo;
                MPI_Recv(&tamano_recibo, 1, MPI_INT, companero, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                
                int *arreglo_recibo = (int*)malloc(tamano_recibo * sizeof(int));
                MPI_Recv(arreglo_recibo, tamano_recibo, MPI_INT, companero, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                
                int *nuevo_mezclado = mezclar(arreglo_mezclado, tamano_actual, arreglo_recibo, tamano_recibo);
                
                if(arreglo_mezclado != arreglo_local) {
                    free(arreglo_mezclado);
                }
                free(arreglo_recibo);
                
                arreglo_mezclado = nuevo_mezclado;
                tamano_actual = tamano_actual + tamano_recibo;
            }
        } else {
            int companero = rango - paso;
            if(companero >= 0 && (companero % (2 * paso) == 0)) {
                MPI_Send(&tamano_actual, 1, MPI_INT, companero, 0, MPI_COMM_WORLD);
                MPI_Send(arreglo_mezclado, tamano_actual, MPI_INT, companero, 0, MPI_COMM_WORLD);
                break;
            }
        }
    }
    
    double tiempo_fin = MPI_Wtime();
    
    if(rango == 0) {
        printf("\n--- Arreglo final ordenado globalmente (en proceso 0) ---\n");
        imprimir_arreglo(arreglo_mezclado, n, rango, "(ordenado final)");
        
        int esta_ordenado = 1;
        for(int i = 0; i < n - 1; i++) {
            if(arreglo_mezclado[i] > arreglo_mezclado[i+1]) {
                esta_ordenado = 0;
                break;
            }
        }
        
        printf("\n=== RESULTADOS ===\n");
        printf("Tiempo de mezcla paralela: %.6f segundos\n", tiempo_fin - tiempo_inicio);
        printf("Arreglo ordenado correctamente: %s\n", esta_ordenado ? "SI" : "NO");
        printf("Total de elementos ordenados: %d\n", n);
    }
    
    if(arreglo_mezclado != arreglo_local) {
        free(arreglo_mezclado);
    }
    free(arreglo_local);
    
    MPI_Finalize();
    return 0;
}


