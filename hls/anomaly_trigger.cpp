#include "anomaly_trigger.h"

static void read_events(hls::stream<word_t> &in, hls::stream<event_t> &events, ap_uint<32> n_events) {
    for (ap_uint<32> e = 0; e < n_events; e++) {
        event_t event;
        for (int w = 0; w < trigger::N_IN_WORDS; w++) {
            #pragma HLS UNROLL
            word_t word = in.read();
            for (int k = 0; k < trigger::VALUES_PER_WORD; k++) {
                #pragma HLS UNROLL
                int i = w * trigger::VALUES_PER_WORD + k;
                if (i < trigger::N_INPUTS) {
                    event.x[i].range() = word.data.range(16 * k + 15, 16 * k);
                }
            }
        }
        events.write(event);
    }
}

static void encode_events(hls::stream<event_t> &events, hls::stream<latent_t> &latents, ap_uint<32> n_events) {
    for (ap_uint<32> e = 0; e < n_events; e++) {
        event_t event = events.read();
        latent_t latent;
        anomaly_encoder(event.x, latent.mu, latent.log_var);
        latents.write(latent);
    }
}

static void write_events(hls::stream<latent_t> &latents, hls::stream<word_t> &out, ap_uint<32> n_events,
                         ap_uint<32> threshold_bits, ap_uint<32> &n_triggered) {
    threshold_t threshold;
    threshold.range() = threshold_bits;
    ap_uint<32> count = 0;
    for (ap_uint<32> e = 0; e < n_events; e++) {
        latent_t latent = latents.read();
        score_t score = 0;
        for (int i = 0; i < trigger::N_LATENT; i++) {
            #pragma HLS UNROLL
            score_t mu_square = latent.mu[i] * latent.mu[i];
            score_t log_var_square = latent.log_var[i] * latent.log_var[i];
            score += (mu_square >> 1) + (log_var_square >> 2);
        }
        bool fire = score > threshold;
        score_out_t readback = score;
        count += fire;

        word_t first;
        first.data.range(15, 0) = latent.mu[0].range();
        first.data.range(31, 16) = latent.mu[1].range();
        first.data.range(47, 32) = latent.mu[2].range();
        first.data.range(63, 48) = latent.log_var[0].range();
        first.keep = -1;
        first.strb = -1;
        first.last = 0;
        out.write(first);

        word_t second;
        second.data.range(15, 0) = latent.log_var[1].range();
        second.data.range(31, 16) = latent.log_var[2].range();
        second.data.range(62, 32) = readback.range();
        second.data[63] = fire;
        second.keep = -1;
        second.strb = -1;
        second.last = (e == n_events - 1);
        out.write(second);
    }
    n_triggered = count;
}

void anomaly_trigger(hls::stream<word_t> &in, hls::stream<word_t> &out, ap_uint<32> n_events, ap_uint<32> threshold,
                     ap_uint<32> &n_triggered) {
    #pragma HLS INTERFACE mode=axis port=in
    #pragma HLS INTERFACE mode=axis port=out
    #pragma HLS INTERFACE mode=s_axilite port=n_events bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=threshold bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=n_triggered bundle=control
    #pragma HLS INTERFACE mode=s_axilite port=return bundle=control
    #pragma HLS DATAFLOW
    hls::stream<event_t> events("events");
    hls::stream<latent_t> latents("latents");
    #pragma HLS STREAM variable=events depth=2
    #pragma HLS STREAM variable=latents depth=2
    read_events(in, events, n_events);
    encode_events(events, latents, n_events);
    write_events(latents, out, n_events, threshold, n_triggered);
}
