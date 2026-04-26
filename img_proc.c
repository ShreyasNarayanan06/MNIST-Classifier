#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

uint32_t endian_swap(uint32_t val) {
    return ((val << 24) & 0xFF000000) |
            ((val <<  8) & 0x00FF0000) |
            ((val >>  8) & 0x0000FF00) |
            ((val >> 24) & 0x000000FF);
}

unsigned char* MNIST_image_read(char* path, int* image_num_out, int* image_sizes_out) {
    FILE* fptr = fopen(path, "rb");
    
    if(fptr == NULL) return NULL;
    
    uint32_t magic, num_images, rows, cols;
    
    fread(&magic, 4, 1, fptr);
    fread(&num_images, 4, 1, fptr);
    fread(&rows, 4, 1, fptr);
    fread(&cols, 4, 1, fptr);
    
    
    *image_num_out = endian_swap(num_images);
    
    rows = endian_swap(rows);
    cols = endian_swap(cols);
    
    *image_sizes_out = rows * cols;
    
    int total_bytes = (*image_num_out) * (*image_sizes_out);
    unsigned char* image_data = malloc(total_bytes);
    
    fread(image_data, 1, total_bytes, fptr);
    
    fclose(fptr);
    
    return image_data;
}

unsigned char* MNIST_label_read(char* path, int* num_labels_out) {
    FILE* fptr = fopen(path, "rb");
    if(fptr == NULL) return NULL;
    
    uint32_t magic, num_labels;
    
    fread(&magic, 4, 1, fptr);
    fread(&num_labels, 4, 1, fptr);
    
    *num_labels_out = endian_swap(num_labels);
    
    unsigned char* label_data = malloc(*num_labels_out);
    fread(label_data, 1, *num_labels_out, fptr);
    
    fclose(fptr);
    
    return label_data;
}