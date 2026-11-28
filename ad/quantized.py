"""QKeras fixed-point VAE encoder for FPGA deployment."""
import math

import numpy as np
from qkeras import QActivation, QDense, quantized_bits
from qkeras.utils import _add_supported_quantized_objects
from tensorflow import keras

from ad.data import INPUT_BITS, INPUT_INTEGER_BITS, N_INPUTS, N_OBJECTS, PT_SCALE
from ad.models import LATENT_DIM

OUTPUT_BITS = 16
INPUT_BN_BITS = 16
HIDDEN_INTEGER_BITS = 3
DENSE_LAYERS = ["enc1_dense", "enc2_dense", "mu", "log_var"]
ACTIVATION_LAYERS = ["input_bn", "enc1_act", "enc2_act", "mu", "log_var"]


def integer_bits_for(max_abs, bits):
    """Integer bits (sign excluded) so that [-2^i, 2^i) covers max_abs, kept within [0, bits - 2]."""
    needed = 0 if max_abs < 1.0 else math.floor(math.log2(max_abs)) + 1
    return int(min(max(needed, 0), bits - 2))


def fixed_quantizer(bits, integer):
    """QKeras quantizer equivalent to ap_fixed<bits, integer + 1> with rounding and saturation."""
    return quantized_bits(bits, integer, alpha=1)


def profile_ranges(float_vae, x):
    """Largest absolute weight or bias per dense layer, and largest absolute activation on x."""
    weights = {name: float(max(np.abs(array).max() for array in float_vae.get_layer(name).get_weights()))
               for name in DENSE_LAYERS}
    probe = keras.Model(float_vae.input, [float_vae.get_layer(name).output for name in ACTIVATION_LAYERS])
    outputs = probe.predict(x, batch_size=8192, verbose=0)
    activations = {name: float(np.abs(values).max()) for name, values in zip(ACTIVATION_LAYERS, outputs)}
    return {"weights": weights, "activations": activations}


def quantized_dense(units, bits, max_abs, name):
    """QDense with weights and biases on a bits-wide fixed-point grid sized by max_abs."""
    integer = integer_bits_for(max_abs, bits)
    return QDense(units, kernel_quantizer=fixed_quantizer(bits, integer), bias_quantizer=fixed_quantizer(bits, integer), name=name)


def hardware_bn_weights(float_bn_weights, epsilon):
    """Frozen input BN weights on pT / 256 inputs that reproduce the float input BN on raw pT exactly."""
    gamma, beta, mean, variance = float_bn_weights
    scale = gamma / np.sqrt(variance + epsilon)
    feature_scale = np.tile(np.array([PT_SCALE, 1.0, 1.0], dtype=np.float32), N_OBJECTS)
    return [scale * feature_scale, beta - mean * scale, np.zeros_like(mean), np.full_like(variance, 1.0 - epsilon)]


def quantized_encoder(inputs, bits, ranges):
    """Encoder: ap_fixed<16,4> input, frozen 16-bit input BN, bits-wide weights and hidden activations, 16-bit outputs.
    Hidden activations follow a batch normalization, so they use a fixed [-8, 8) range and outliers saturate."""
    x = QActivation(fixed_quantizer(INPUT_BITS, INPUT_INTEGER_BITS), name="input_q")(inputs)
    x = keras.layers.BatchNormalization(name="input_bn", trainable=False)(x)
    integer = integer_bits_for(ranges["activations"]["input_bn"], INPUT_BN_BITS)
    x = QActivation(fixed_quantizer(INPUT_BN_BITS, integer), name="input_bn_q")(x)
    for name, units in [("enc1", 32), ("enc2", 16)]:
        x = quantized_dense(units, bits, ranges["weights"][f"{name}_dense"], f"{name}_dense")(x)
        x = keras.layers.BatchNormalization(name=f"{name}_bn")(x)
        x = keras.layers.LeakyReLU(name=f"{name}_act")(x)
        x = QActivation(fixed_quantizer(bits, min(HIDDEN_INTEGER_BITS, bits - 2)), name=f"{name}_q")(x)
    heads = []
    for name in ["mu", "log_var"]:
        head = quantized_dense(LATENT_DIM, bits, ranges["weights"][name], name)(x)
        integer = integer_bits_for(ranges["activations"][name], OUTPUT_BITS)
        heads.append(QActivation(fixed_quantizer(OUTPUT_BITS, integer), name=f"{name}_q")(head))
    return heads


def build_quantized_encoder(bits, ranges):
    """Fixed-point encoder model returning (mu, log_var)."""
    inputs = keras.Input(shape=(N_INPUTS,), name="inputs")
    return keras.Model(inputs, quantized_encoder(inputs, bits, ranges), name=f"vae_encoder_q{bits}")


def load_float_weights(float_model, quantized_model):
    """Copy float weights by layer name; the input BN gets the constants for the pT / 256 input."""
    names = {layer.name for layer in float_model.layers}
    for layer in quantized_model.layers:
        if layer.weights and layer.name in names and layer.name != "input_bn":
            layer.set_weights(float_model.get_layer(layer.name).get_weights())
    float_bn = float_model.get_layer("input_bn")
    quantized_model.get_layer("input_bn").set_weights(hardware_bn_weights(float_bn.get_weights(), float_bn.epsilon))


def compile_distillation(encoder, teacher_mu, teacher_log_var, learning_rate, clipnorm):
    """Train the quantized encoder to reproduce the float (mu, log_var), each MSE normalized by the teacher variance."""
    weights = [1.0 / float(np.var(teacher_mu)), 1.0 / float(np.var(teacher_log_var))]
    optimizer = keras.optimizers.Adam(learning_rate, clipnorm=clipnorm)
    encoder.compile(optimizer=optimizer, loss=["mse", "mse"], loss_weights=weights)


def quantized_custom_objects():
    """Custom objects needed to load a saved QKeras model."""
    objects = {}
    _add_supported_quantized_objects(objects)
    return objects
