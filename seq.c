#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int ReferenceID;
    int Size; // Size of the reference in bytes
} Reference;

void process_batch(Reference* batch, int batch_size, float* ratio_fpga, float* ratio_gpu) {
    int load_fpga = 0, load_gpu = 0;
    int current_fpga = 0, current_gpu = 0;
    
    // Assigning references using a greedy strategy
    for (int i = 0; i < batch_size; i++) {
        int size = batch[i].Size;
        float target_fpga = *ratio_fpga * batch_size;
        float target_gpu = *ratio_gpu * batch_size;

        if ((target_fpga - current_fpga) >= (target_gpu - current_gpu)) {
            // Assign to FPGA
            current_fpga += size;
            load_fpga += size;
        } else {
            // Assign to GPU
            current_gpu += size;
            load_gpu += size;
        }
    }

    // Simulating processing time (in reality, you will want to measure actual time)
    float time_fpga = current_fpga / 1000.0; // Placeholder for processing time
    float time_gpu = current_gpu / 1000.0;   // Placeholder for processing time

    // Update workload ratio for next batch
    float total_time = time_fpga + time_gpu;
    *ratio_fpga = time_gpu / total_time;
    *ratio_gpu = time_fpga / total_time;
}

int main() {
    int batch_size = 10;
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
