#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define BATCH_SIZE 10

typedef struct {
    int ReferenceID;
    int Size;
} Reference;

__global__ void process_batch_kernel(Reference* batch, int batch_size, float* ratio_fpga, float* ratio_gpu, 
                                      int* current_fpga, int* current_gpu, float* time_fpga, float* time_gpu) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx < batch_size) {
        int size = batch[idx].Size;
        float target_fpga = *ratio_fpga * batch_size;
        float target_gpu = *ratio_gpu * batch_size;

        // Greedy assignment of references to FPGA or GPU
        if ((target_fpga - *current_fpga) >= (target_gpu - *current_gpu)) {
            atomicAdd(current_fpga, size);  // Use atomic operation to avoid race conditions
        } else {
            atomicAdd(current_gpu, size);  // Use atomic operation to avoid race conditions
        }
    }
}

void process_batch(Reference* batch, int batch_size, float* ratio_fpga, float* ratio_gpu) {
    Reference* d_batch;
    int* d_current_fpga, *d_current_gpu;
    float *d_time_fpga, *d_time_gpu;

    // Allocate device memory
    cudaMalloc(&d_batch, batch_size * sizeof(Reference));
    cudaMalloc(&d_current_fpga, sizeof(int));
    cudaMalloc(&d_current_gpu, sizeof(int));
    cudaMalloc(&d_time_fpga, sizeof(float));
    cudaMalloc(&d_time_gpu, sizeof(float));

    // Copy data to the device
    cudaMemcpy(d_batch, batch, batch_size * sizeof(Reference), cudaMemcpyHostToDevice);
    cudaMemset(d_current_fpga, 0, sizeof(int));
    cudaMemset(d_current_gpu, 0, sizeof(int));

    // Launch kernel with one block and `batch_size` threads
    process_batch_kernel<<<1, batch_size>>>(d_batch, batch_size, ratio_fpga, ratio_gpu, d_current_fpga, d_current_gpu, d_time_fpga, d_time_gpu);

    // Copy the results back to host
    int current_fpga, current_gpu;
    cudaMemcpy(&current_fpga, d_current_fpga, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&current_gpu, d_current_gpu, sizeof(int), cudaMemcpyDeviceToHost);

    // Simulate execution time (in reality, use actual time measures)
    float time_fpga = current_fpga / 1000.0; // Placeholder
    float time_gpu = current_gpu / 1000.0;   // Placeholder

    // Update workload ratio for the next batch
    float total_time = time_fpga + time_gpu;
    *ratio_fpga = time_gpu / total_time;
    *ratio_gpu = time_fpga / total_time;

    // Free device memory
    cudaFree(d_batch);
    cudaFree(d_current_fpga);
    cudaFree(d_current_gpu);
    cudaFree(d_time_fpga);
    cudaFree(d_time_gpu);
}

int main() {
    int batch_size = BATCH_SIZE;
    float ratio_fpga = 0.5, ratio_gpu = 0.5;

    // Sample data: List of references (ReferenceID, Size)
    Reference references[] = {
        {1, 100}, {2, 150}, {3, 200}, {4, 120}, {5, 180}, 
        {6, 250}, {7, 300}, {8, 100}, {9, 90}, {10, 110}
    };

    int num_references = sizeof(references) / sizeof(references[0]);
    
    while (num_references > 0) {
        // Take next batch of references
        Reference batch[batch_size];
        for (int i = 0; i < batch_size && num_references > 0; i++, num_references--) {
            batch[i] = references[num_references - 1];
        }

        process_batch(batch, batch_size, &ratio_fpga, &ratio_gpu);
    }

    return 0;
}
