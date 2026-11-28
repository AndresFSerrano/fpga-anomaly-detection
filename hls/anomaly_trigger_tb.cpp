#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "anomaly_trigger.h"

namespace nnet {
bool trace_enabled = false;
std::map<std::string, void *> *trace_outputs = NULL;
size_t trace_type_size = sizeof(double);
}

int main() {
    std::ifstream vectors("vectors.txt");
    if (!vectors) {
        printf("missing vectors.txt\n");
        return 1;
    }
    unsigned long long n_events = 0;
    unsigned long long threshold = 0;
    vectors >> n_events >> threshold >> std::hex;
    hls::stream<word_t> in;
    hls::stream<word_t> out;
    std::vector<unsigned long long> expected;
    unsigned long long expected_fired = 0;
    for (unsigned long long event = 0; event < n_events; event++) {
        for (int w = 0; w < trigger::N_IN_WORDS; w++) {
            unsigned long long value = 0;
            vectors >> value;
            word_t word;
            word.data = value;
            word.keep = -1;
            word.strb = -1;
            word.last = (event == n_events - 1) && (w == trigger::N_IN_WORDS - 1);
            in.write(word);
        }
        for (int w = 0; w < trigger::N_OUT_WORDS; w++) {
            unsigned long long value = 0;
            vectors >> value;
            expected.push_back(value);
        }
        expected_fired += expected.back() >> 63;
    }
    ap_uint<32> n_triggered = 0;
    anomaly_trigger(in, out, n_events, threshold, n_triggered);
    int errors = 0;
    for (unsigned long long index = 0; index < expected.size(); index++) {
        word_t word = out.read();
        unsigned long long got = word.data.to_uint64();
        bool last_ok = word.last == (index == expected.size() - 1);
        if (got != expected[index] || !last_ok) {
            if (errors < 10) {
                printf("word %llu got %016llx expected %016llx last %d\n", index, got, expected[index], (int)word.last);
            }
            errors++;
        }
    }
    if (n_triggered != expected_fired) {
        printf("n_triggered %u expected %llu\n", (unsigned)n_triggered, expected_fired);
        errors++;
    }
    printf("events %llu fired %u errors %d\n", n_events, (unsigned)n_triggered, errors);
    return errors == 0 ? 0 : 1;
}
