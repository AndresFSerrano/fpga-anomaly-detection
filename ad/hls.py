"""hls4ml conversion helpers: explicit fixed-point types, Windows emulation build, I/O packing and the trigger score."""
import ctypes
import math
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

MINGW_BIN = Path("Z:/Xilinx/Vitis_HLS/2022.2/tps/mingw/8.3.0/win64.o/nt/bin")
BASH = Path("C:/Program Files/Git/bin/bash.exe")
FRACTION_BITS = 32
INPUT_BN_FRACTION_BITS = 24
ALPHA_FRACTION_BITS = 25
HIDDEN_INTEGER_BITS = 3
INPUT_TYPE = (16, 4)
OUTPUT_TYPE = (16, 1)
WORD_BITS = 64
VALUES_PER_WORD = 4
N_LATENT = 3
WIDE_MULTIPLIER_LATENCY = 4


def quantize_fixed(x, bits, integer):
    """Round half to even onto the ap_fixed<bits, integer> grid with saturation (integer bits include the sign)."""
    scale = 2.0 ** (bits - integer)
    limit = 2.0 ** (bits - 1)
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * scale), -limit, limit - 1) / scale


def quantize_relu(x, bits, integer):
    """ReLU rounded half to even onto the ap_ufixed<bits, integer> grid with saturation, as QKeras quantized_relu."""
    scale = 2.0 ** (bits - integer)
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * scale), 0, 2.0 ** bits - 1) / scale


def fixed(bits, integer, exact_cast=False):
    """hls4ml precision string; exact_cast adds convergent rounding and saturation as QKeras does."""
    return f"fixed<{bits},{integer},RND_CONV,SAT>" if exact_cast else f"fixed<{bits},{integer}>"


def integer_bits_signed(max_abs):
    """Integer bits including the sign so that max_abs fits."""
    return max(1, math.floor(math.log2(max_abs)) + 2) if max_abs > 0 else 1


def wide(max_abs, fraction=FRACTION_BITS):
    """Signed type with the given fractional bits that holds max_abs."""
    integer = integer_bits_signed(max_abs)
    return fixed(integer + fraction, integer)


def batchnorm_constants(layer):
    """Scale and bias that a Keras BatchNormalization applies at inference."""
    gamma, beta, mean, variance = layer.get_weights()
    scale = gamma / np.sqrt(variance + layer.epsilon)
    return scale, beta - mean * scale


TRUNK = ["input_q", "input_bn", "input_bn_q", "enc1_dense", "enc1_bn", "enc1_act", "enc1_q",
         "enc2_dense", "enc2_bn", "enc2_act", "enc2_q"]
HEADS = [("mu", "mu_q"), ("log_var", "log_var_q")]


def quantizer_grid(quantizer):
    """(bits, integer bits with sign) of a QKeras quantized_bits quantizer."""
    return int(quantizer.bits), int(quantizer.integer) + 1


def apply_layer(layer, values):
    """Float64 evaluation of one encoder layer with the QKeras fixed-point semantics."""
    kind = type(layer).__name__
    if kind == "QActivation" and type(layer.quantizer).__name__ == "quantized_relu":
        return quantize_relu(values, int(layer.quantizer.bits), int(layer.quantizer.integer))
    if kind == "QActivation":
        return quantize_fixed(values, *quantizer_grid(layer.quantizer))
    if kind == "BatchNormalization":
        gamma, beta, mean, variance = [array.astype(np.float64) for array in layer.get_weights()]
        scale = gamma / np.sqrt(variance + layer.epsilon)
        return values * scale + (beta - mean * scale)
    if kind == "QDense":
        kernel, bias = layer.get_weights()
        kernel = quantize_fixed(kernel, *quantizer_grid(layer.kernel_quantizer_internal))
        return values @ kernel + quantize_fixed(bias, *quantizer_grid(layer.bias_quantizer_internal))
    if kind == "LeakyReLU":
        return np.where(values > 0, values, float(layer.alpha) * values)
    raise ValueError(f"unsupported layer {layer.name}")


def reference_forward(model, x):
    """(mu, log_var) of the QKeras encoder evaluated in float64, free of float32 rounding."""
    values = np.asarray(x, dtype=np.float64)
    for name in TRUNK:
        values = apply_layer(model.get_layer(name), values)
    return [apply_layer(model.get_layer(head_q), apply_layer(model.get_layer(head), values)) for head, head_q in HEADS]


def layer_precisions(model, ranges):
    """Explicit hls4ml precisions: exact Dense accumulators, wide BN constants, exact float32 alpha, QKeras casts.
    The input BN rounds once, straight into the type of the quantizer that follows it."""
    input_type = fixed(*INPUT_TYPE, exact_cast=True)
    bn_integer = integer_bits_signed(ranges["activations"]["input_bn"])
    hidden_fraction = 12 - (HIDDEN_INTEGER_BITS + 1)
    weight_fraction = 12 - 1
    precisions = {"inputs": {"result": input_type}, "input_q": {"result": input_type},
                  "input_bn_q": {"result": fixed(16, bn_integer, exact_cast=True)}}
    dense = {"enc1_dense": (57 * 2.0 ** (bn_integer - 1) + 1, 16 - bn_integer + weight_fraction),
             "enc2_dense": (32 * 2.0 ** HIDDEN_INTEGER_BITS + 1, hidden_fraction + weight_fraction),
             "mu": (16 * 2.0 ** HIDDEN_INTEGER_BITS + 1, hidden_fraction + weight_fraction),
             "log_var": (16 * 2.0 ** HIDDEN_INTEGER_BITS + 1, hidden_fraction + weight_fraction)}
    for name, (bound, fraction) in dense.items():
        integer = integer_bits_signed(bound)
        exact = fixed(integer + fraction, integer)
        precisions[name] = {"accum": exact, "result": exact}
        precisions[f"{name}_linear"] = {"result": exact}
    scale, bias = batchnorm_constants(model.get_layer("input_bn"))
    precisions["input_bn"] = {"scale": wide(float(np.abs(scale).max()), INPUT_BN_FRACTION_BITS),
                              "bias": wide(float(np.abs(bias).max()), INPUT_BN_FRACTION_BITS),
                              "result": precisions["input_bn_q"]["result"]}
    hidden_integer = HIDDEN_INTEGER_BITS + 3
    for name in ["enc1_bn", "enc2_bn"]:
        scale, bias = batchnorm_constants(model.get_layer(name))
        precisions[name] = {"scale": wide(float(np.abs(scale).max())), "bias": wide(float(np.abs(bias).max())),
                            "result": f"fixed<{hidden_integer + FRACTION_BITS},{hidden_integer},TRN,SAT>"}
    hidden_output = fixed(12, HIDDEN_INTEGER_BITS + 1, exact_cast=True)
    for name in ["enc1_act", "enc2_act"]:
        precisions[name] = {"param": fixed(ALPHA_FRACTION_BITS + 1, 1), "result": hidden_output}
        precisions[name.replace("_act", "_q")] = {"result": hidden_output}
    return precisions


def apply_precisions(config, precisions):
    """Overwrite the Precision entries of an hls4ml name-granularity config."""
    for name, values in precisions.items():
        if name in config["LayerName"]:
            config["LayerName"][name].setdefault("Precision", {}).update(values)
    return config


def share_activation_multipliers(output_dir):
    """Let the LeakyReLU multipliers be shared over reuse_factor cycles, as hls4ml already does for BatchNorm."""
    path = Path(output_dir) / "firmware" / "nnet_utils" / "nnet_activation.h"
    text = path.read_text(encoding="utf-8")
    head = "void leaky_relu(data_T data[CONFIG_T::n_in], param_T alpha, res_T res[CONFIG_T::n_in]) {\n"
    signature = head + "    #pragma HLS PIPELINE\n"
    shared = (head + "    #pragma HLS PIPELINE II=CONFIG_T::reuse_factor\n"
              "    #pragma HLS ALLOCATION operation instances=mul limit=CONFIG_T::n_in / CONFIG_T::reuse_factor + 1\n")
    if signature in text:
        path.write_text(text.replace(signature, shared), encoding="utf-8")
    return shared in path.read_text(encoding="utf-8")


def bind_latency(text, old, new):
    """Replace old by new in a header once; True when the header ends up with new in it."""
    if old in text:
        text = text.replace(old, new)
    return text, new in text


def pipeline_wide_multipliers(output_dir, latency=WIDE_MULTIPLIER_LATENCY):
    """Give the wide BatchNorm and LeakyReLU products their own pipelined DSP multiplier (BIND_OP latency).
    The arithmetic is untouched, so the emulation stays bit-exact; only the schedule gets longer."""
    utils = Path(output_dir) / "firmware" / "nnet_utils"
    pragma = f"#pragma HLS BIND_OP variable=scaled op=mul impl=dsp latency={latency}"
    product = "CONFIG_T::template product<data_T, typename CONFIG_T::scale_t>::product(data[ires], scale[ires])"
    normalize = (f"            res[ires] = {product} +\n                        bias[ires];\n",
                 f"            auto scaled = {product};\n            {pragma}\n            res[ires] = scaled + bias[ires];\n")
    leaky = ("        else\n            res[ii] = alpha * datareg;\n",
             f"        else {{\n            auto scaled = alpha * datareg;\n            {pragma}\n            res[ii] = scaled;\n        }}\n")
    done = []
    for name, (old, new) in [("nnet_batchnorm.h", normalize), ("nnet_activation.h", leaky)]:
        path = utils / name
        text, ok = bind_latency(path.read_text(encoding="utf-8"), old, new)
        path.write_text(text, encoding="utf-8")
        done.append(ok)
    return all(done)


def compile_emulation(hls_model):
    """Write the hls4ml project and build its C++ emulation library with the Vitis MinGW g++ through Git Bash."""
    if hls_model._top_function_lib is not None:
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]
        kernel32.FreeLibrary(hls_model._top_function_lib._handle)
        hls_model._top_function_lib = None
    hls_model.write()
    output_dir = Path(hls_model.config.get_output_dir())
    share_activation_multipliers(output_dir)
    pipeline_wide_multipliers(output_dir)
    env = dict(os.environ, PATH=f"{MINGW_BIN};{os.environ['PATH']}")
    result = subprocess.run([str(BASH), "build_lib.sh"], cwd=output_dir, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stdout + result.stderr)
    os.add_dll_directory(str(MINGW_BIN))
    name = f"{hls_model.config.get_project_name()}-{hls_model.config.get_config_value('Stamp')}.so"
    hls_model._top_function_lib = ctypes.cdll.LoadLibrary(str(output_dir / "firmware" / name))


def poly_score(mu, log_var):
    """Exp-free D_KL: 0.5 * sum(mu^2 + log_var^2 / 2), exact in float64 for 16-bit fixed-point inputs."""
    mu, log_var = np.asarray(mu, dtype=np.float64), np.asarray(log_var, dtype=np.float64)
    return 0.5 * np.sum(mu ** 2 + 0.5 * log_var ** 2, axis=-1)


def to_raw(values, bits, integer):
    """Two's-complement integer codes of ap_fixed<bits, integer> values."""
    codes = np.round(np.asarray(values, dtype=np.float64) * 2.0 ** (bits - integer)).astype(np.int64)
    return codes & ((1 << bits) - 1)


def pack_words(raw_codes, bits=16):
    """Pack rows of bits-wide codes into little-endian 64-bit words, VALUES_PER_WORD per word, zero padded."""
    n_events, n_values = raw_codes.shape
    n_words = -(-n_values // VALUES_PER_WORD)
    padded = np.zeros((n_events, n_words * VALUES_PER_WORD), dtype=np.uint64)
    padded[:, :n_values] = raw_codes.astype(np.uint64)
    shifts = np.arange(VALUES_PER_WORD, dtype=np.uint64) * np.uint64(bits)
    grouped = padded.reshape(n_events, n_words, VALUES_PER_WORD) << shifts
    return np.bitwise_or.reduce(grouped, axis=2)


def score_code(score, fraction_bits=30):
    """Unsigned code of the score truncated to fraction_bits, as written to the threshold register."""
    return np.floor(np.asarray(score, dtype=np.float64) * 2.0 ** fraction_bits).astype(np.uint64)


def output_words(mu, log_var, threshold_code):
    """Expected output words per event: (mu0, mu1, mu2, log_var0) and (log_var1, log_var2, 31-bit score, trigger bit)."""
    mu_codes, log_var_codes = to_raw(mu, *OUTPUT_TYPE), to_raw(log_var, *OUTPUT_TYPE)
    first = pack_words(np.column_stack([mu_codes, log_var_codes[:, :1]]))[:, 0]
    score = poly_score(mu, log_var)
    fire = score > threshold_code / 2.0 ** 30
    second = (log_var_codes[:, 1].astype(np.uint64) | (log_var_codes[:, 2].astype(np.uint64) << np.uint64(16))
              | (score_code(score, 29) << np.uint64(32)) | (fire.astype(np.uint64) << np.uint64(63)))
    return first, second, fire


def write_vectors(path, x, mu, log_var, threshold_code):
    """Test vectors for the HLS testbench: header (events, threshold code), then 15 input and 2 output words per event."""
    inputs = pack_words(to_raw(x, *INPUT_TYPE))
    first, second, fire = output_words(mu, log_var, threshold_code)
    lines = [f"{len(x)} {threshold_code}"]
    for index in range(len(x)):
        words = " ".join(f"{int(word):x}" for word in inputs[index])
        lines.append(f"{words} {int(first[index]):x} {int(second[index]):x}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(fire.sum())


def sequential_top(output_dir, project):
    """Drop the DATAFLOW pragma of the hls4ml top so its layers run one after another without channel FIFOs."""
    path = Path(output_dir) / "firmware" / f"{project}.cpp"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("    #pragma HLS DATAFLOW\n", ""), encoding="utf-8")
    return "#pragma HLS DATAFLOW" not in path.read_text(encoding="utf-8")


def report_integer(text):
    """Integer field of a csynth report, None when the tool writes undef."""
    return int(text) if text and text.strip().isdigit() else None


def csynth_summary(xml_path):
    """Latency, interval, estimated clock and resources (with % of the device) from a Vitis HLS csynth XML report."""
    root = ElementTree.parse(xml_path).getroot()
    latency = root.find("PerformanceEstimates/SummaryOfOverallLatency")
    clock = float(root.findtext("PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"))
    target = float(root.findtext("UserAssignments/TargetClockPeriod"))
    cycles = report_integer(latency.findtext("Worst-caseLatency"))
    summary = {"latency_cycles": cycles, "latency_ns": None if cycles is None else round(cycles * target, 1),
               "interval_cycles": report_integer(latency.findtext("Interval-max")), "estimated_clock_ns": clock,
               "timing_met": clock <= target}
    for resource in ["BRAM_18K", "DSP", "FF", "LUT"]:
        used = int(root.findtext(f"AreaEstimates/Resources/{resource}"))
        available = int(root.findtext(f"AreaEstimates/AvailableResources/{resource}"))
        summary[resource] = used
        summary[f"{resource}_pct"] = round(100.0 * used / available, 1)
    return summary


def loop_iteration_latency(xml_path):
    """Worst iteration latency of the first loop in a csynth XML report (per-event latency of a batch loop)."""
    root = ElementTree.parse(xml_path).getroot()
    loop = root.find("PerformanceEstimates/SummaryOfLoopLatency")[0]
    return report_integer(loop.findtext("IterationLatency/range/max") or loop.findtext("IterationLatency"))
