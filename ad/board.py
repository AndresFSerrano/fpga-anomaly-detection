"""Shared by the PC and the PYNQ-Z1: register map, output words, bit-exact checks and the .hwh address map."""
from xml.etree import ElementTree

import numpy as np

N_IN_WORDS = 15
N_OUT_WORDS = 2
WORD_BYTES = 8
DMA_BASE = 0x40400000
TRIGGER_BASE = 0x43C00000
PROBE_BASE = 0x43C10000
DMA_VLNV = "xilinx.com:ip:axi_dma:"
TRIGGER_VLNV = "user:hls:anomaly_trigger:"
PROBE_VLNV = "xilinx.com:module_ref:axis_probe:"
FCLK0_MHZ = 100.0
DMA_LENGTH_BITS = 26
AP_CTRL, N_EVENTS, THRESHOLD, N_TRIGGERED = 0x00, 0x10, 0x18, 0x20
MM2S_DMACR, MM2S_DMASR, MM2S_SA, MM2S_LENGTH = 0x00, 0x04, 0x18, 0x28
S2MM_DMACR, S2MM_DMASR, S2MM_DA, S2MM_LENGTH = 0x30, 0x34, 0x48, 0x58
DMA_RUN, DMA_RESET, DMA_IDLE, DMA_ERRORS = 0x1, 0x4, 0x2, 0x70
AP_START, AP_DONE_OR_IDLE = 0x1, 0x6
AFI0_BASE, AFI_RDCHAN_CTRL, AFI_WRCHAN_CTRL, AFI_32BIT = 0xF8008000, 0x00, 0x14, 0x1
PROBE_CLEAR, PROBE_ID, PROBE_ID_VALUE, PROBE_DONE = 0x00, 0x04, 0x50524F42, 0x2
PROBE_REGISTERS = {"status": 0x00, "first_out": 0x08, "last_out": 0x0C, "in_beats": 0x10, "out_beats": 0x14,
                   "min_interval": 0x18, "max_interval": 0x1C, "gap": 0x20, "last_in": 0x24}
PROBE_GAP_REVISION = 2
FABRIC_COLUMNS = ["fabric_first_cycles", "fabric_batch_cycles", "fabric_first_us", "fabric_batch_us",
                  "fabric_interval_min", "fabric_interval_max", "fabric_beats_ok"]
GAP_COLUMNS = ["fabric_gap_cycles", "fabric_gap_min", "fabric_gap_max", "fabric_last_in_cycles"]
INPUT_FRACTION_BITS = 12
N_INPUTS = 57
SCORE_FRACTION_BITS = 32
THRESHOLD_FRACTION_BITS = 30
TRIGGER_SHIFT = np.uint64(63)


def max_events():
    """Largest batch the 26-bit DMA length register can move in one MM2S transfer."""
    return (2 ** DMA_LENGTH_BITS - 1) // (N_IN_WORDS * WORD_BYTES)


def signed(codes, bits=16):
    """Two's-complement integers from unsigned bit fields."""
    codes = np.asarray(codes, dtype=np.int64)
    return np.where(codes >= 1 << (bits - 1), codes - (1 << bits), codes)


def unpack_inputs(words):
    """Input values of each event from its 15 AXI words (ap_fixed<16,4>, four per word)."""
    words = np.asarray(words, dtype=np.uint64).reshape(-1, N_IN_WORDS)
    shifts = np.arange(4, dtype=np.uint64) * np.uint64(16)
    codes = ((words[:, :, None] >> shifts) & np.uint64(0xFFFF)).reshape(len(words), -1)[:, :N_INPUTS]
    return signed(codes) / 2.0 ** INPUT_FRACTION_BITS


def unpack_outputs(words):
    """Fields of the two output words per event: mu and log_var codes, 31-bit score code and trigger bit."""
    words = np.asarray(words, dtype=np.uint64).reshape(-1, N_OUT_WORDS)
    shifts = np.arange(4, dtype=np.uint64) * np.uint64(16)
    first = (words[:, :1] >> shifts) & np.uint64(0xFFFF)
    second = (words[:, 1:] >> shifts[:2]) & np.uint64(0xFFFF)
    return {"mu": signed(first[:, :3]), "log_var": signed(np.column_stack([first[:, 3], second])),
            "score": ((words[:, 1] >> np.uint64(32)) & np.uint64(2 ** 31 - 1)).astype(np.int64),
            "trigger": (words[:, 1] >> TRIGGER_SHIFT).astype(bool)}


def compare_outputs(got, expected):
    """Bit-exact comparison per event and per field; first_mismatch is -1 when everything matches."""
    got = np.asarray(got, dtype=np.uint64).reshape(-1, N_OUT_WORDS)
    expected = np.asarray(expected, dtype=np.uint64).reshape(-1, N_OUT_WORDS)
    if got.shape != expected.shape:
        raise ValueError(f"shape {got.shape} against {expected.shape}")
    equal = np.all(got == expected, axis=1)
    result = {"n_events": int(len(equal)), "events_bit_exact": int(equal.sum())}
    got_fields, expected_fields = unpack_outputs(got), unpack_outputs(expected)
    for name, values in got_fields.items():
        differs = (values != expected_fields[name]).reshape(len(equal), -1).any(axis=1)
        result[f"{name}_mismatches"] = int(differs.sum())
    mismatches = np.flatnonzero(~equal)
    result["first_mismatch"] = int(mismatches[0]) if len(mismatches) else -1
    result["bit_exact"] = bool(equal.all())
    return result


def score_codes(score):
    """Exact score in units of 2^-32, the internal ap_ufixed<34,2> sum of the IP."""
    return np.round(np.asarray(score, dtype=np.float64) * 2.0 ** SCORE_FRACTION_BITS).astype(np.uint64)


def with_threshold(expected, scores, threshold_code):
    """Expected words for another threshold register value; only the trigger bit changes."""
    expected = np.array(expected, dtype=np.uint64).reshape(-1, N_OUT_WORDS)
    shift = np.uint64(SCORE_FRACTION_BITS - THRESHOLD_FRACTION_BITS)
    fire = np.asarray(scores, dtype=np.uint64) > (np.uint64(threshold_code) << shift)
    mask = np.uint64(2 ** 63 - 1)
    expected[:, 1] = (expected[:, 1] & mask) | (fire.astype(np.uint64) << TRIGGER_SHIFT)
    return expected


def count_triggers(words):
    """Number of events whose trigger bit is set."""
    return int((np.asarray(words, dtype=np.uint64).reshape(-1, N_OUT_WORDS)[:, 1] >> TRIGGER_SHIFT).sum())


def tile_events(array, n_events):
    """The rows of array repeated in order until there are n_events of them."""
    array = np.asarray(array)
    reps = -(-n_events // len(array))
    return np.tile(array, (reps,) + (1,) * (array.ndim - 1))[:n_events]


def hwh_address_map(path):
    """{instance: (base, high, vlnv)} of the register blocks the PS sees in a Vivado .hwh file."""
    root = ElementTree.parse(path).getroot()
    modules = list(root.iter("MODULE"))
    vlnv = {module.get("INSTANCE"): module.get("VLNV") for module in modules}
    result = {}
    for module in modules:
        if module.get("MODTYPE") != "processing_system7":
            continue
        for item in module.iter("MEMRANGE"):
            if item.get("MEMTYPE") == "REGISTER":
                instance = item.get("INSTANCE")
                result[instance] = (int(item.get("BASEVALUE"), 16), int(item.get("HIGHVALUE"), 16), vlnv.get(instance))
    return result


def hwh_parameters(path, instance):
    """Top-level CONFIG parameters of one instance in a .hwh file."""
    root = ElementTree.parse(path).getroot()
    for module in root.iter("MODULE"):
        if module.get("INSTANCE") == instance:
            return {item.get("NAME"): item.get("VALUE") for item in module.find("PARAMETERS")}
    raise KeyError(instance)


def find_ip(ip_dict, vlnv_prefix):
    """(name, base address) of the single ip_dict entry whose type starts with vlnv_prefix."""
    matches = [(name, int(entry["phys_addr"])) for name, entry in ip_dict.items()
               if str(entry.get("type", "")).startswith(vlnv_prefix)]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} cores of type {vlnv_prefix}")
    return matches[0]


def pl_estimate_us(n_events, first_event_cycles, interval_cycles, clock_mhz=FCLK0_MHZ):
    """Pure PL time of a batch from the HLS schedule: one full latency, then one interval per extra event."""
    return (first_event_cycles + (np.asarray(n_events) - 1) * interval_cycles) / clock_mhz


def linear_fit(n_events, times_us):
    """Least-squares slope (us per event) and intercept (us) of batch time against batch size."""
    slope, intercept = np.polyfit(np.asarray(n_events, dtype=float), np.asarray(times_us, dtype=float), 1)
    return float(slope), float(intercept)


def gap_fit(n_events, gap_cycles):
    """Least-squares II and c + L of the cycles from the last input word to the first result, c + L + (N - 1) II."""
    return linear_fit(np.asarray(n_events, dtype=float) - 1, gap_cycles)


def probe_complete(reading, n_events):
    """Whether a probe reading saw every input and output beat of the batch and its closing TLAST."""
    return (reading["in_beats"] == n_events * N_IN_WORDS and reading["out_beats"] == n_events * N_OUT_WORDS
            and bool(reading["status"] & PROBE_DONE))


def fabric_columns(n_events, first, batch, interval_min, interval_max, beats_ok, clock_mhz=FCLK0_MHZ, gap=None):
    """Timing-row columns of the probe: cycles and us to the first and last output beat, event interval range, and
    when gap is (median, min, max, last input beat) the cycles from the last input word to the first output word."""
    single = n_events < 2
    values = [int(first), int(batch), round(first / clock_mhz, 3), round(batch / clock_mhz, 3),
              None if single else int(interval_min), None if single else int(interval_max), bool(beats_ok)]
    columns = dict(zip(FABRIC_COLUMNS, values))
    columns.update(zip(GAP_COLUMNS, [None] * len(GAP_COLUMNS) if gap is None else [int(value) for value in gap]))
    return columns


def upper_median(values):
    """Middle value of the sorted values, the upper one for an even count, as bench.cpp takes it."""
    return sorted(values)[len(values) // 2]


def fabric_from_readings(readings, n_events, clock_mhz=FCLK0_MHZ, gap=False):
    """Probe columns of one batch size from the readings of its repetitions, with the medians bench.cpp takes."""
    gap_values = None
    if gap:
        gaps = [int(signed(reading["gap"], 32)) for reading in readings]
        last_in = upper_median([reading["last_in"] for reading in readings])
        gap_values = (upper_median(gaps), min(gaps), max(gaps), last_in)
    return fabric_columns(n_events, upper_median([reading["first_out"] for reading in readings]),
                          upper_median([reading["last_out"] for reading in readings]),
                          min(reading["min_interval"] for reading in readings),
                          max(reading["max_interval"] for reading in readings),
                          all(probe_complete(reading, n_events) for reading in readings), clock_mhz, gap_values)
