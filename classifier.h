typedef struct {
    float* weights; //z = W * x + b
    float* biases;

    float* z;
    float* activation_out; // The activation function makes sure that the output isnt linear. for now we will use relu

    float* d_weights; // The gradient for the weights computed by the loss function
    float* d_biases; // The gradient for the biases computed by the loss function

    int out_size; //output size
    int in_size; //input size
} layer;

typedef struct {
    layer* layers;
    int num_layers;
} network;

float relu(float input);
void softmax(float* input, float* output, int size);
float cross_entropy_loss(float* predictions, int correct_label);
float compute_loss(float real, float pred);

layer layer_init(int in_size, int out_size);
network network_init(int num_layers, int* layer_sizes);

void forward_pass(float* input_data, layer* l, int is_output_layer);
void network_forward_pass(network* n, float* initial_input);

void layer_backward_pass(layer* l, float* input_data, float* dZ, float* dX_prev);
void network_backward_pass(network* n, float* initial_input, int correct_label);

void update_parameters(network* n, float learning_rate);

void layer_free(layer* l);
void network_free(network* n);
