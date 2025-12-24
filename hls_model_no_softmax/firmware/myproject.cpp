#include <iostream>

#include "myproject.h"
#include "parameters.h"


void myproject(
    input_t input_layer[561],
    result_t layer6_out[6]
) {

    // hls-fpga-machine-learning insert IO
    #pragma HLS ARRAY_RESHAPE variable=input_layer complete dim=0
    #pragma HLS ARRAY_PARTITION variable=layer6_out complete dim=0
    #pragma HLS INTERFACE ap_vld port=input_layer,layer6_out 
    #pragma HLS DATAFLOW

    // hls-fpga-machine-learning insert load weights
#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        nnet::load_weights_from_txt<dense_1_weight_t, 35904>(w2, "w2.txt");
        nnet::load_weights_from_txt<dense_1_bias_t, 64>(b2, "b2.txt");
        nnet::load_weights_from_txt<dense_2_weight_t, 2048>(w4, "w4.txt");
        nnet::load_weights_from_txt<dense_2_bias_t, 32>(b4, "b4.txt");
        nnet::load_weights_from_txt<output_layer_weight_t, 192>(w6, "w6.txt");
        nnet::load_weights_from_txt<output_layer_bias_t, 6>(b6, "b6.txt");
        loaded_weights = true;    }
#endif
    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    dense_1_result_t layer2_out[64];
    #pragma HLS ARRAY_PARTITION variable=layer2_out complete dim=0

    layer3_t layer3_out[64];
    #pragma HLS ARRAY_PARTITION variable=layer3_out complete dim=0

    dense_2_result_t layer4_out[32];
    #pragma HLS ARRAY_PARTITION variable=layer4_out complete dim=0

    layer5_t layer5_out[32];
    #pragma HLS ARRAY_PARTITION variable=layer5_out complete dim=0

    nnet::dense<input_t, dense_1_result_t, config2>(input_layer, layer2_out, w2, b2); // dense_1

    nnet::relu<dense_1_result_t, layer3_t, relu_config3>(layer2_out, layer3_out); // dense_1_relu

    nnet::dense<layer3_t, dense_2_result_t, config4>(layer3_out, layer4_out, w4, b4); // dense_2

    nnet::relu<dense_2_result_t, layer5_t, relu_config5>(layer4_out, layer5_out); // dense_2_relu

    nnet::dense<layer5_t, result_t, config6>(layer5_out, layer6_out, w6, b6); // output_layer

}

