#ifndef ANOMALY_TRIGGER_H_
#define ANOMALY_TRIGGER_H_

#include "ap_axi_sdata.h"
#include "ap_fixed.h"
#include "ap_int.h"
#include "hls_stream.h"

#include "anomaly_student.h"

namespace trigger {
const int N_INPUTS = 57;
const int VALUES_PER_WORD = 4;
const int N_IN_WORDS = (N_INPUTS + VALUES_PER_WORD - 1) / VALUES_PER_WORD;
const int N_OUT_WORDS = 2;
const int MAX_EVENTS = 2048;
const int INPUT_SHIFT[N_INPUTS] = {3, 5, -1, 3, 0, -1, 8, 4, 3, 10, 5, 5, 13, 5, 5, 3, 0, -1, 8, 4, 3, 11, 5, 5, 13, 5, 5,
                                   3, 0, 0, 4, 1, 1, 6, 1, 1, 7, 2, 2, 7, 3, 3, 8, 3, 3, 8, 4, 4, 9, 4, 4, 10, 5, 5, 10, 5, 5};
}

template <typename X, typename Y> Y network_output(void (*)(X *, Y *));

typedef ap_axiu<64, 0, 0, 0> word_t;
typedef ap_uint<64> stored_word_t;
typedef ap_uint<32> outcome_t;
typedef ap_fixed<16, 4> board_t;
typedef ap_fixed<34, 18> shifted_t;
typedef decltype(network_output(anomaly_student)) student_t;
typedef ap_ufixed<34, 2> score_t;
typedef ap_ufixed<32, 2> threshold_t;
typedef ap_ufixed<31, 2> score_out_t;

void anomaly_trigger(hls::stream<word_t> &in, hls::stream<word_t> &out, ap_uint<32> n_events, ap_uint<32> threshold,
                     ap_uint<32> &n_triggered);

#endif
