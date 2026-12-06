#include "anomaly_trigger.h"

void anomaly_trigger(hls::stream<word_t> &in, hls::stream<word_t> &out, ap_uint<32> n_events, ap_uint<32> threshold,
                     ap_uint<32> &n_triggered) {
    #pragma HLS INTERFACE mode=axis port=in
    #pragma HLS INTERFACE mode=axis port=out
    #pragma HLS INTERFACE mode=s_axilite port=n_events bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=threshold bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=n_triggered bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=return bundle=control
    static stored_word_t events[trigger::MAX_EVENTS][trigger::N_IN_WORDS];
    #pragma HLS ARRAY_PARTITION variable=events type=complete dim=2
    static outcome_t outcomes[trigger::MAX_EVENTS];
    threshold_t limit;
    limit.range() = threshold;
    ap_uint<32> count = 0;

load:
    for (ap_uint<32> e = 0; e < n_events; e++) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=2048
        #pragma HLS PIPELINE II=trigger::N_IN_WORDS
        for (int w = 0; w < trigger::N_IN_WORDS; w++) {
            events[e][w] = in.read().data;
        }
    }

run:
    for (ap_uint<32> e = 0; e < n_events; e++) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=2048
        #pragma HLS PIPELINE II=1
        input_t x[trigger::N_INPUTS];
        #pragma HLS ARRAY_PARTITION variable=x complete
        for (int w = 0; w < trigger::N_IN_WORDS; w++) {
            stored_word_t word = events[e][w];
            for (int k = 0; k < trigger::VALUES_PER_WORD; k++) {
                int i = w * trigger::VALUES_PER_WORD + k;
                if (i < trigger::N_INPUTS) {
                    board_t value;
                    value.range() = word.range(16 * k + 15, 16 * k);
                    shifted_t wide = value;
                    int shift = trigger::INPUT_SHIFT[i];
                    x[i] = (shift >= 0) ? (input_t)(wide << shift) : (input_t)(wide >> -shift);
                }
            }
        }
        student_t y[1];
        anomaly_student(x, y);
        score_t score = 0;
        if (y[0] > 0) {
            score = y[0];
        }
        bool fire = score > limit;
        score_out_t readback = score;
        count += fire;
        outcome_t outcome = 0;
        outcome.range(30, 0) = readback.range();
        outcome[31] = fire;
        outcomes[e] = outcome;
    }

drain:
    for (ap_uint<32> e = 0; e < n_events; e++) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=2048
        #pragma HLS PIPELINE II=trigger::N_OUT_WORDS
        outcome_t outcome = outcomes[e];

        word_t first;
        first.data = 0;
        first.keep = -1;
        first.strb = -1;
        first.last = 0;
        out.write(first);

        word_t second;
        second.data = 0;
        second.data.range(62, 32) = outcome.range(30, 0);
        second.data[63] = outcome[31];
        second.keep = -1;
        second.strb = -1;
        second.last = (e == n_events - 1);
        out.write(second);
    }
    n_triggered = count;
}
