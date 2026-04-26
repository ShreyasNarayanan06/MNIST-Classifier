#include "classifier.h"
#include "img_proc.h"
#include <stdlib.h>
#include <stdio.h>

#define num_epochs 50
#define learning_rate 0.001f

int main() {
    int num_images, img_size;
    
    unsigned char* images = MNIST_image_read("MNIST-Example/train-images-idx3-ubyte", &num_images, &img_size);
    
    int num_labels;
    unsigned char* labels = MNIST_label_read("MNIST-Example/train-labels.idx1-ubyte", &num_labels);
    
    int layer_sizes[] = {img_size, 128, 10}; 
    
    network n = network_init(2, layer_sizes);
    
    float* float_img = malloc(img_size * sizeof(float));
    
    for(int i = 0; i < num_epochs; i++) {
        for(int j = 0; j < num_images; j++) {
            for(int k = 0; k < img_size; k++) {
                float_img[k] = images[j * img_size + k] / 255.0f;
            }
            
            network_forward_pass(&n, float_img);
            
            network_backward_pass(&n, float_img, labels[j]);
            update_parameters(&n, learning_rate);
        }
        printf("epoch %d complete\n", i+1);
    }
    
    free(images);
    free(labels);

    int num_test_imgs, test_img_size, num_test_labels;
    unsigned char* test_imgs = MNIST_image_read("MNIST-Example/t10k-images-idx3-ubyte", &num_test_imgs, &test_img_size);
    unsigned char* test_labels = MNIST_label_read("MNIST-Example/t10k-labels-idx1-ubyte", &num_test_labels);

    int correct = 0;
    for(int i = 0; i < num_test_imgs; i++) {
        for(int k = 0; k < test_img_size; k++) {
            float_img[k] = test_imgs[i * test_img_size + k] / 255.0f;
        }
        
        network_forward_pass(&n, float_img);
        
        layer* out = &n.layers[n.num_layers - 1];
        int pred = 0;
        for(int k = 1; k < out->out_size; k++) {
            if(out->activation_out[k] > out->activation_out[pred]) pred = k;
        }
        
        if(pred == test_labels[i]) correct++;
    }
    
    printf("Test Accuracy: %.2f%%\n", (float)correct / num_test_imgs * 100.0f);

    free(test_imgs);
    free(test_labels);
    free(float_img);
    network_free(&n);
    
    return 0;
}