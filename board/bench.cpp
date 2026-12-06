#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "anomaly_trigger.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace nnet {
bool trace_enabled = false;
std::map<std::string, void *> *trace_outputs = NULL;
size_t trace_type_size = sizeof(double);
}

typedef std::chrono::steady_clock steady;

static double elapsed_us(steady::time_point start) {
    return std::chrono::duration<double, std::micro>(steady::now() - start).count();
}

static std::vector<uint64_t> read_words(const char *path, size_t count) {
    std::vector<uint64_t> words(count);
    FILE *file = fopen(path, "rb");
    if (!file || fread(words.data(), sizeof(uint64_t), count, file) != count) {
        fprintf(stderr, "cannot read %zu words from %s\n", count, path);
        exit(1);
    }
    fclose(file);
    return words;
}

static std::vector<unsigned> parse_sizes(const char *text) {
    std::vector<unsigned> sizes;
    std::string list(text);
    size_t start = 0;
    while (start < list.size()) {
        size_t end = list.find(',', start);
        if (end == std::string::npos) {
            end = list.size();
        }
        sizes.push_back((unsigned)strtoul(list.substr(start, end - start).c_str(), NULL, 0));
        start = end + 1;
    }
    return sizes;
}

static unsigned run_software(const uint64_t *inputs, uint64_t *outputs, unsigned n_events, unsigned threshold) {
    hls::stream<word_t> in;
    hls::stream<word_t> out;
    size_t n_in = (size_t)n_events * trigger::N_IN_WORDS;
    for (size_t i = 0; i < n_in; i++) {
        word_t word;
        word.data = inputs[i];
        word.keep = -1;
        word.strb = -1;
        word.last = i == n_in - 1;
        in.write(word);
    }
    ap_uint<32> n_triggered = 0;
    anomaly_trigger(in, out, n_events, threshold, n_triggered);
    for (size_t i = 0; i < (size_t)n_events * trigger::N_OUT_WORDS; i++) {
        outputs[i] = out.read().data.to_uint64();
    }
    return n_triggered.to_uint();
}

static void print_timing(const char *path, unsigned n_events, std::vector<double> &times) {
    std::sort(times.begin(), times.end());
    printf("timing,%s,%u,%zu,%.3f,%.3f\n", path, n_events, times.size(), times[times.size() / 2], times[0]);
    fflush(stdout);
}

static int mode_run(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: bench run INPUTS N_EVENTS THRESHOLD OUTPUTS\n");
        return 1;
    }
    unsigned n_events = (unsigned)strtoul(argv[3], NULL, 0);
    unsigned threshold = (unsigned)strtoul(argv[4], NULL, 0);
    std::vector<uint64_t> inputs = read_words(argv[2], (size_t)n_events * trigger::N_IN_WORDS);
    std::vector<uint64_t> outputs((size_t)n_events * trigger::N_OUT_WORDS);
    steady::time_point start = steady::now();
    unsigned n_triggered = run_software(inputs.data(), outputs.data(), n_events, threshold);
    double us = elapsed_us(start);
    FILE *file = fopen(argv[5], "wb");
    if (!file || fwrite(outputs.data(), sizeof(uint64_t), outputs.size(), file) != outputs.size()) {
        fprintf(stderr, "cannot write %s\n", argv[5]);
        return 1;
    }
    fclose(file);
    printf("check,arm,%u,%u,%.3f\n", n_events, n_triggered, us);
    return 0;
}

static int mode_arm(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: bench arm INPUTS THRESHOLD SIZES MIN_SECONDS\n");
        return 1;
    }
    unsigned threshold = (unsigned)strtoul(argv[3], NULL, 0);
    std::vector<unsigned> sizes = parse_sizes(argv[4]);
    double min_us = atof(argv[5]) * 1e6;
    unsigned largest = *std::max_element(sizes.begin(), sizes.end());
    std::vector<uint64_t> inputs = read_words(argv[2], (size_t)largest * trigger::N_IN_WORDS);
    std::vector<uint64_t> outputs((size_t)largest * trigger::N_OUT_WORDS);
    run_software(inputs.data(), outputs.data(), 1, threshold);
    for (unsigned n_events : sizes) {
        std::vector<double> times;
        steady::time_point first = steady::now();
        do {
            steady::time_point start = steady::now();
            run_software(inputs.data(), outputs.data(), n_events, threshold);
            times.push_back(elapsed_us(start));
        } while (elapsed_us(first) < min_us);
        print_timing("arm", n_events, times);
    }
    return 0;
}

#ifdef __linux__
namespace regs {
const unsigned AP_CTRL = 0x00;
const unsigned N_EVENTS = 0x10;
const unsigned THRESHOLD = 0x18;
const unsigned N_TRIGGERED = 0x20;
const unsigned MM2S_DMACR = 0x00;
const unsigned MM2S_DMASR = 0x04;
const unsigned MM2S_SA = 0x18;
const unsigned MM2S_LENGTH = 0x28;
const unsigned S2MM_DMACR = 0x30;
const unsigned S2MM_DMASR = 0x34;
const unsigned S2MM_DA = 0x48;
const unsigned S2MM_LENGTH = 0x58;
const unsigned DMA_IDLE = 0x2;
const unsigned DMA_ERRORS = 0x70;
const unsigned AP_DONE_OR_IDLE = 0x6;
const unsigned PROBE_CLEAR = 0x00;
const unsigned PROBE_STATUS = 0x00;
const unsigned PROBE_FIRST_OUT = 0x08;
const unsigned PROBE_LAST_OUT = 0x0C;
const unsigned PROBE_IN_BEATS = 0x10;
const unsigned PROBE_OUT_BEATS = 0x14;
const unsigned PROBE_MIN_INTERVAL = 0x18;
const unsigned PROBE_MAX_INTERVAL = 0x1C;
const unsigned PROBE_GAP = 0x20;
const unsigned PROBE_LAST_IN = 0x24;
const unsigned PROBE_DONE = 0x2;
}

struct probe_stats {
    std::vector<uint32_t> first_out;
    std::vector<uint32_t> last_out;
    std::vector<int32_t> gap;
    std::vector<uint32_t> last_in;
    uint32_t min_interval;
    uint32_t max_interval;
    bool beats_ok;
};

template <typename T> static T median(std::vector<T> &values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

static void read_probe(volatile uint32_t *probe, unsigned n_events, probe_stats &stats) {
    stats.first_out.push_back((uint32_t)probe[regs::PROBE_FIRST_OUT / 4]);
    stats.last_out.push_back((uint32_t)probe[regs::PROBE_LAST_OUT / 4]);
    stats.gap.push_back((int32_t)probe[regs::PROBE_GAP / 4]);
    stats.last_in.push_back((uint32_t)probe[regs::PROBE_LAST_IN / 4]);
    stats.min_interval = std::min(stats.min_interval, (uint32_t)probe[regs::PROBE_MIN_INTERVAL / 4]);
    stats.max_interval = std::max(stats.max_interval, (uint32_t)probe[regs::PROBE_MAX_INTERVAL / 4]);
    stats.beats_ok = stats.beats_ok && probe[regs::PROBE_IN_BEATS / 4] == n_events * trigger::N_IN_WORDS &&
                     probe[regs::PROBE_OUT_BEATS / 4] == n_events * trigger::N_OUT_WORDS &&
                     (probe[regs::PROBE_STATUS / 4] & regs::PROBE_DONE);
}

static volatile uint32_t *map_registers(int fd, unsigned long base) {
    void *map = mmap(NULL, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)base);
    if (map == MAP_FAILED) {
        fprintf(stderr, "mmap of 0x%lx failed\n", base);
        exit(1);
    }
    return (volatile uint32_t *)map;
}

static unsigned run_pl(volatile uint32_t *dma, volatile uint32_t *ip, uint32_t in_phys, uint32_t out_phys,
                       unsigned n_events, unsigned threshold) {
    ip[regs::N_EVENTS / 4] = n_events;
    ip[regs::THRESHOLD / 4] = threshold;
    ip[regs::AP_CTRL / 4] = 1;
    dma[regs::S2MM_DMACR / 4] = 1;
    dma[regs::S2MM_DA / 4] = out_phys;
    dma[regs::S2MM_LENGTH / 4] = n_events * trigger::N_OUT_WORDS * 8;
    dma[regs::MM2S_DMACR / 4] = 1;
    dma[regs::MM2S_SA / 4] = in_phys;
    dma[regs::MM2S_LENGTH / 4] = n_events * trigger::N_IN_WORDS * 8;
    steady::time_point start = steady::now();
    while (!(dma[regs::S2MM_DMASR / 4] & regs::DMA_IDLE) || !(ip[regs::AP_CTRL / 4] & regs::AP_DONE_OR_IDLE)) {
        if ((dma[regs::S2MM_DMASR / 4] | dma[regs::MM2S_DMASR / 4]) & regs::DMA_ERRORS || elapsed_us(start) > 5e6) {
            fprintf(stderr, "pl run failed: mm2s 0x%08x s2mm 0x%08x ctrl 0x%08x\n", dma[regs::MM2S_DMASR / 4],
                    dma[regs::S2MM_DMASR / 4], ip[regs::AP_CTRL / 4]);
            exit(2);
        }
    }
    return ip[regs::N_TRIGGERED / 4];
}

static int mode_pl(int argc, char **argv) {
    if (argc != 10) {
        fprintf(stderr, "usage: bench pl DMA_BASE IP_BASE PROBE_BASE IN_PHYS OUT_PHYS THRESHOLD SIZES MIN_SECONDS\n");
        return 1;
    }
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        fprintf(stderr, "cannot open /dev/mem\n");
        return 1;
    }
    volatile uint32_t *dma = map_registers(fd, strtoul(argv[2], NULL, 0));
    volatile uint32_t *ip = map_registers(fd, strtoul(argv[3], NULL, 0));
    volatile uint32_t *probe = map_registers(fd, strtoul(argv[4], NULL, 0));
    uint32_t in_phys = (uint32_t)strtoul(argv[5], NULL, 0);
    uint32_t out_phys = (uint32_t)strtoul(argv[6], NULL, 0);
    unsigned threshold = (unsigned)strtoul(argv[7], NULL, 0);
    std::vector<unsigned> sizes = parse_sizes(argv[8]);
    double min_us = atof(argv[9]) * 1e6;
    for (unsigned n_events : sizes) {
        std::vector<double> times;
        probe_stats stats = {{}, {}, {}, {}, UINT32_MAX, 0, true};
        unsigned n_triggered = 0;
        steady::time_point first = steady::now();
        do {
            probe[regs::PROBE_CLEAR / 4] = 1;
            steady::time_point start = steady::now();
            n_triggered = run_pl(dma, ip, in_phys, out_phys, n_events, threshold);
            times.push_back(elapsed_us(start));
            read_probe(probe, n_events, stats);
        } while (elapsed_us(first) < min_us || times.size() < 10);
        printf("check,pl,%u,%u,0\n", n_events, n_triggered);
        print_timing("pl", n_events, times);
        printf("fabric,pl,%u,%zu,%u,%u,%u,%u,%d,%d,%d,%d,%u\n", n_events, stats.first_out.size(),
               median(stats.first_out), median(stats.last_out), stats.min_interval, stats.max_interval,
               stats.beats_ok ? 1 : 0, median(stats.gap), *std::min_element(stats.gap.begin(), stats.gap.end()),
               *std::max_element(stats.gap.begin(), stats.gap.end()), median(stats.last_in));
        fflush(stdout);
    }
    close(fd);
    return 0;
}
#else
static int mode_pl(int, char **) {
    fprintf(stderr, "pl mode needs Linux and /dev/mem\n");
    return 1;
}
#endif

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "run") == 0) {
        return mode_run(argc, argv);
    }
    if (argc > 1 && strcmp(argv[1], "arm") == 0) {
        return mode_arm(argc, argv);
    }
    if (argc > 1 && strcmp(argv[1], "pl") == 0) {
        return mode_pl(argc, argv);
    }
    fprintf(stderr, "usage: bench run|arm|pl ...\n");
    return 1;
}
