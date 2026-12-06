"""Distilled student: a small QKeras MLP that regresses the teacher's log score from the 15-word board input."""
import numpy as np
from qkeras import QActivation, QDense, quantized_bits, quantized_relu
from tensorflow import keras

from ad.data import N_INPUTS
from ad.hls import apply_layer, batchnorm_constants, fixed, integer_bits_signed, quantizer_grid, score_code
from ad.quantized import fixed_quantizer

INPUT_SHIFTS = (3, 5, -1, 3, 0, -1, 8, 4, 3, 10, 5, 5, 13, 5, 5, 3, 0, -1, 8, 4, 3, 11, 5, 5, 13, 5, 5, 3, 0, 0, 4, 1, 1,
                6, 1, 1, 7, 2, 2, 7, 3, 3, 8, 3, 3, 8, 4, 4, 9, 4, 4, 10, 5, 5, 10, 5, 5)
STUDENT_INPUT_TYPE = (16, 10)
WEIGHT_INTEGER_BITS = 1
BIAS_TYPE = (12, 3)
ACTIVATION_INTEGER_BITS = 4
STUDENT_OUTPUT_TYPE = (16, 2)
LOG2_FLOOR = -26.0
LOG2_SCALE = 8.0
THRESHOLD_FRACTION_BITS = 30


def input_shifts(teacher):
    """Powers of two closest to the scales of the teacher's input batch normalization on the board inputs."""
    scale, _ = batchnorm_constants(teacher.get_layer("input_bn"))
    return tuple(int(shift) for shift in np.round(np.log2(np.abs(scale))))


def student_inputs(x):
    """Board inputs (pT / 256, eta, phi on ap_fixed<16,4>) times 2^INPUT_SHIFTS, truncated and saturated onto ap_fixed<16,10>."""
    bits, integer = STUDENT_INPUT_TYPE
    scale = 2.0 ** (bits - integer)
    codes = np.floor(np.asarray(x, dtype=np.float64) * 2.0 ** np.array(INPUT_SHIFTS) * scale)
    return np.clip(codes, -2.0 ** (bits - 1), 2.0 ** (bits - 1) - 1) / scale


def log_score_target(score):
    """Regression target (log2 score + 26) / 8: inside [0, 4) for every teacher score, scores below 2^-26 at 0."""
    floored = np.maximum(np.asarray(score, dtype=np.float64), 2.0 ** LOG2_FLOOR)
    return (np.log2(floored) - LOG2_FLOOR) / LOG2_SCALE


def teacher_equivalent(target):
    """Teacher score that a target value stands for, the inverse of log_score_target."""
    return 2.0 ** (np.asarray(target, dtype=np.float64) * LOG2_SCALE + LOG2_FLOOR)


def build_student(hidden, weight_bits, activation_bits, name="student"):
    """57 -> hidden quantized ReLU layers -> 1, weights on ap_fixed<weight_bits,2>, output on ap_fixed<16,3>."""
    inputs = keras.Input(shape=(N_INPUTS,), name="inputs")
    x = inputs
    for index, units in enumerate(list(hidden) + [1], start=1):
        last = index == len(hidden) + 1
        x = QDense(units, kernel_quantizer=fixed_quantizer(weight_bits, WEIGHT_INTEGER_BITS),
                   bias_quantizer=fixed_quantizer(BIAS_TYPE[0], BIAS_TYPE[1]), name="out" if last else f"fc{index}")(x)
        if not last:
            x = QActivation(quantized_relu(activation_bits, ACTIVATION_INTEGER_BITS), name=f"relu{index}")(x)
    outputs = QActivation(quantized_bits(STUDENT_OUTPUT_TYPE[0], STUDENT_OUTPUT_TYPE[1], alpha=1), name="out_q")(x)
    return keras.Model(inputs, outputs, name=name)


def student_forward(model, x):
    """Student output evaluated in float64 with the QKeras fixed-point semantics, free of float32 rounding."""
    values = np.asarray(x, dtype=np.float64)
    for layer in model.layers[1:]:
        values = apply_layer(layer, values)
    return values[:, 0]


def student_precisions(model):
    """Explicit hls4ml precisions: the student input type, exact Dense accumulators and the QKeras casts."""
    bits, integer = STUDENT_INPUT_TYPE
    precisions = {"inputs": {"result": f"fixed<{bits},{integer},TRN,SAT>"}}
    fraction, bound = bits - integer, 2.0 ** (integer - 1)
    for layer in model.layers[1:]:
        if type(layer).__name__ == "QDense":
            weight_bits, weight_integer = quantizer_grid(layer.kernel_quantizer_internal)
            bias_bits, bias_integer = quantizer_grid(layer.bias_quantizer_internal)
            fraction = max(fraction + weight_bits - weight_integer, bias_bits - bias_integer)
            bound = layer.kernel.shape[0] * bound * 2.0 ** (weight_integer - 1) + 2.0 ** (bias_integer - 1)
            accum_integer = integer_bits_signed(bound)
            exact = fixed(accum_integer + fraction, accum_integer)
            precisions[layer.name] = {"weight": fixed(weight_bits, weight_integer), "bias": fixed(bias_bits, bias_integer),
                                      "accum": exact, "result": exact}
            precisions[f"{layer.name}_linear"] = {"result": exact}
        elif type(layer.quantizer).__name__ == "quantized_relu":
            relu_bits, relu_integer = int(layer.quantizer.bits), int(layer.quantizer.integer)
            precisions[layer.name] = {"result": f"ufixed<{relu_bits},{relu_integer},RND_CONV,SAT>"}
            fraction, bound = relu_bits - relu_integer, 2.0 ** relu_integer
        else:
            cast_bits, cast_integer = quantizer_grid(layer.quantizer)
            precisions[layer.name] = {"result": fixed(cast_bits, cast_integer, exact_cast=True)}
            fraction, bound = cast_bits - cast_integer, 2.0 ** (cast_integer - 1)
    return precisions


def student_score(y):
    """Trigger score of the student IP: the network output, negative values clamped to zero."""
    return np.maximum(np.asarray(y, dtype=np.float64).reshape(-1), 0.0)


def student_output_words(y, threshold_code):
    """Expected output words in the teacher layout: latent fields zero, then the 31-bit score and the trigger bit."""
    score = student_score(y)
    fire = score > threshold_code / 2.0 ** THRESHOLD_FRACTION_BITS
    second = (score_code(score, 29) << np.uint64(32)) | (fire.astype(np.uint64) << np.uint64(63))
    return np.zeros(len(score), dtype=np.uint64), second, fire


def describe(hidden, weight_bits, activation_bits):
    """Architecture and bit widths in one short string, e.g. 57-16-1 w8 a10."""
    return f"57-{'-'.join(str(units) for units in hidden)}-1 w{weight_bits} a{activation_bits}"
