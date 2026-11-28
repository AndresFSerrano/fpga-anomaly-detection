import numpy as np
from tensorflow import keras

from ad.data import N_INPUTS, PT_SCALE
from ad.models import build_vae
from ad.quantized import (build_quantized_encoder, compile_distillation, hardware_bn_weights, integer_bits_for,
                          load_float_weights, quantized_custom_objects)

RANGES = {"weights": {"enc1_dense": 3.0, "enc2_dense": 0.8, "mu": 1.5, "log_var": 0.5},
          "activations": {"input_bn": 300.0, "enc1_act": 6.0, "enc2_act": 5.0, "mu": 20.0, "log_var": 4.0}}


def test_integer_bits_for_covers_range_and_respects_cap():
    assert integer_bits_for(0.3, 8) == 0
    assert integer_bits_for(1.0, 8) == 1
    assert integer_bits_for(3.0, 8) == 2
    assert integer_bits_for(4.0, 8) == 3
    assert integer_bits_for(100.0, 4) == 2


def test_quantized_encoder_copies_float_weights_and_quantizes_outputs(tmp_path):
    _, float_encoder = build_vae(0.1)
    encoder = build_quantized_encoder(8, RANGES)
    load_float_weights(float_encoder, encoder)
    assert np.allclose(encoder.get_layer("enc1_dense").get_weights()[0], float_encoder.get_layer("enc1_dense").get_weights()[0])
    x = np.random.default_rng(1).normal(size=(16, N_INPUTS)).astype(np.float32)
    mu, log_var = [array.numpy() for array in encoder(x)]
    assert mu.shape == (16, 3) and log_var.shape == (16, 3)
    assert np.allclose(mu * 2 ** 10, np.round(mu * 2 ** 10))
    path = tmp_path / "encoder.h5"
    encoder.save(path)
    loaded = keras.models.load_model(path, custom_objects=quantized_custom_objects(), compile=False)
    assert np.allclose(loaded.predict(x, verbose=0)[0], mu)


def test_hardware_bn_weights_reproduce_raw_input_bn():
    rng = np.random.default_rng(2)
    gamma, beta = rng.uniform(0.5, 2.0, N_INPUTS), rng.normal(size=N_INPUTS)
    mean, variance = rng.uniform(0.0, 50.0, N_INPUTS), rng.uniform(1e-6, 400.0, N_INPUTS)
    raw = rng.uniform(0.0, 300.0, size=(5, N_INPUTS))
    hardware = raw / np.tile([PT_SCALE, 1.0, 1.0], 19)
    epsilon = 1e-3
    expected = gamma * (raw - mean) / np.sqrt(variance + epsilon) + beta
    scale, offset, zero_mean, unit_variance = hardware_bn_weights([gamma, beta, mean, variance], epsilon)
    result = scale * (hardware - zero_mean) / np.sqrt(unit_variance + epsilon) + offset
    assert np.allclose(result, expected)


def test_distillation_step_runs_with_frozen_input_bn():
    _, float_encoder = build_vae(1.0)
    encoder = build_quantized_encoder(6, RANGES)
    load_float_weights(float_encoder, encoder)
    frozen = encoder.get_layer("input_bn").get_weights()[0].copy()
    x = np.random.default_rng(3).uniform(0.0, 1.0, size=(256, N_INPUTS)).astype(np.float32)
    teacher = [array.numpy() for array in float_encoder(x)]
    compile_distillation(encoder, *teacher, 1e-3, 1.0)
    encoder.fit(x, teacher, epochs=1, batch_size=64, verbose=0)
    assert np.array_equal(encoder.get_layer("input_bn").get_weights()[0], frozen)
