//#include "img_proc.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include "classifier.h"

float relu(float input) {
    return input > 0 ? input : 0;
}

void softmax(float* input, float* output, int size) {
    float sOE = 0.0f;

    for(int i = 0; i < size; i++) {
        output[i] = exp(input[i]);
        sOE += output[i];
    }

    for(int i = 0; i < size; i++) {
        output[i] /= sOE;
    }
}

float cross_entropy_loss(float* predictions, int correct_label) {
    float predicted_prob = predictions[correct_label];

    return -logf(predicted_prob + 1e-7f); //tiny uncertainty added to stop log0
}

layer layer_init(int in_size, int out_size) {
    layer l;
    l.in_size = in_size;
    l.out_size = out_size;

    int weight_counts = in_size * out_size;

    l.weights = malloc(weight_counts * sizeof(float));
    l.biases = calloc(out_size, sizeof(float));

    l.z = malloc(out_size * sizeof(float));
    l.activation_out = malloc(out_size * sizeof(float));

    l.d_weights = malloc(weight_counts * sizeof(float));
    l.d_biases = malloc(out_size * sizeof(float));

    for(int i = 0; i < weight_counts; i++) {
        l.weights[i] = (((float)rand() / RAND_MAX) - 0.5f) * 0.05f; // Add scaling
    }

    return l;
}

network network_init(int num_layers, int* layer_sizes) {
    network n;
    n.num_layers = num_layers;

    n.layers = malloc(num_layers * sizeof(layer));

    for(int i = 0 ; i < num_layers; i++) {
        n.layers[i] = layer_init(layer_sizes[i], layer_sizes[i+1]);
    }

    return n;
}

void forward_pass(float* input_data, layer* l, int is_output_layer) {
    for(int o = 0; o < l->out_size; o++) {
        float sum = l->biases[o];

        for(int i = 0; i < l->in_size; i++) {
            int weight_idx = (o * l->in_size) + i;

           sum += input_data[i] * l->weights[weight_idx];
        }

        l->z[o] = sum;
        l->activation_out[o] = relu(sum);
    }
    if(is_output_layer) {
        softmax(l->z, l->activation_out, l->out_size);
    }
}

void network_forward_pass(network* n, float* initial_input) {
    float* curr = initial_input;

    for(int i = 0; i < n->num_layers; i++) {
        int is_output = (i == n->num_layers - 1);
        forward_pass(curr, &n->layers[i], is_output);
        curr = n->layers[i].activation_out;
    }
}

void layer_backward_pass(layer* l, float* input_data, float* dZ, float* dX_prev) {
    if(dX_prev) {
        for (int i = 0; i < l->in_size; i++) dX_prev[i] = 0.0f;
    }

    for(int o = 0; o < l->out_size; o++) {
        l->d_biases[o] = dZ[o];

        for(int i = 0; i < l->in_size; i++) {
            int weight_idx = (o * l->in_size) + i;

            l->d_weights[weight_idx] = dZ[o] * input_data[i];

            if(dX_prev) dX_prev[i] += dZ[o] * l->weights[weight_idx];
        }
    }
}

void network_backward_pass(network* n, float* initial_input, int correct_label) {
    int last_idx = n->num_layers - 1;
    layer* out_layer = &n->layers[last_idx];

    float* current_dZ = malloc(out_layer->out_size * sizeof(float));

    for (int i = 0; i < out_layer->out_size; i++) {
        current_dZ[i] = out_layer->activation_out[i] - (i == correct_label ? 1.0f : 0.0f);
    }

    for (int i = last_idx; i >= 0; i--) {
        layer* curr = &n->layers[i];

        float* input_data = (i == 0) ? initial_input : n->layers[i-1].activation_out;

        float* prev_dX = NULL;
        if (i > 0) {
            prev_dX = malloc(curr->in_size * sizeof(float));
        }

        layer_backward_pass(curr, input_data, current_dZ, prev_dX);
        free(current_dZ);


        if (i > 0) {
            current_dZ = prev_dX;
            layer* prev = &n->layers[i-1];
            for (int j = 0; j < prev->out_size; j++) {
                current_dZ[j] *= (prev->z[j] > 0) ? 1.0f : 0.0f;
            }
        }
    }
}

float compute_loss(float real, float pred) {
    return real-pred;
}

void update_parameters(network* n, float learning_rate) {
    for(int i = 0; i < n->num_layers; i++) {
        layer* l = &n->layers[i];
        
        for(int o = 0; o < l->out_size; o++) {
            l->biases[o] -= learning_rate * l->d_biases[o]; 
        }
        
        int weight_count = l->in_size * l->out_size;
        for (int w = 0; w < weight_count; w++) {
            l->weights[w] -= learning_rate * l->d_weights[w];
        }
    }
} 

void layer_free(layer* l) {
    free(l->weights);
    free(l->biases);
    free(l->z);
    free(l->activation_out);
    free(l->d_weights);
    free(l->d_biases);
}

void network_free(network* n) {
    for (int i = 0; i < n->num_layers; i++) {
        layer_free(&n->layers[i]);
    }
    free(n->layers);
}