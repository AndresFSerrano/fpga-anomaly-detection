#ifndef ANOMALY_TRIGGER_H_
#define ANOMALY_TRIGGER_H_

#include "ap_axi_sdata.h"
#include "ap_fixed.h"
#include "ap_int.h"
#include "hls_stream.h"

#include "anomaly_encoder.h"

namespace trigger {
const int N_INPUTS = 57;
const int N_LATENT = 3;
const int VALUES_PER_WORD = 4;
const int N_IN_WORDS = (N_INPUTS + VALUES_PER_WORD - 1) / VALUES_PER_WORD;
const int N_OUT_WORDS = 2;
}

typedef ap_axiu<64, 0, 0, 0> word_t;
typedef ap_ufixed<34, 2> score_t;
typedef ap_ufixed<32, 2> threshold_t;
typedef ap_ufixed<31, 2> score_out_t;

struct event_t {
    input_t x[trigger::N_INPUTS];
};

struct latent_t {
    layer19_t mu[trigger::N_LATENT];
    layer20_t log_var[trigger::N_LATENT];
};

void anomaly_trigger(hls::stream<word_t> &in, hls::stream<word_t> &out, ap_uint<32> n_events, ap_uint<32> threshold,
                     ap_uint<32> &n_triggered);

#endif
