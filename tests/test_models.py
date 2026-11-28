import numpy as np
import tensorflow as tf

from ad.data import ETA_LIMITS, N_INPUTS, clean_features, fit_pt_scaler, packed_targets
from ad.models import build_autoencoder, build_vae, kl_divergence, masked_mse
from tests.test_data import synthetic_particles


def raw_output_for(packed):
    """Invert the output rescaling so the reconstruction equals the target on real entries."""
    target = packed[:, :N_INPUTS].reshape(-1, 19, 3)
    raw = np.zeros_like(target)
    raw[:, :, 0] = target[:, :, 0]
    limits = np.where(ETA_LIMITS > 0, ETA_LIMITS, 1.0)
    raw[:, :, 1] = np.arctanh(target[:, :, 1] / limits)
    raw[:, :, 2] = np.arctanh(target[:, :, 2] / np.pi)
    return raw.reshape(-1, N_INPUTS)


def test_masked_mse_ignores_padded_entries():
    features = clean_features(synthetic_particles())
    mean, std = fit_pt_scaler(features)
    packed = packed_targets(features, mean, std)
    output = raw_output_for(packed)
    mask = packed[:, N_INPUTS:]
    noisy = output + (1 - mask) * 7.0
    loss = masked_mse(tf.constant(packed), tf.constant(noisy, dtype=tf.float32)).numpy()
    assert loss.shape == (6,)
    assert np.allclose(loss, 0.0, atol=1e-6)
    shifted = noisy + mask * 0.1 * np.tile([1.0, 0.0, 0.0], 19)
    assert np.all(masked_mse(tf.constant(packed), tf.constant(shifted, dtype=tf.float32)).numpy() > 0)


def test_kl_divergence_is_zero_at_prior():
    zeros = tf.zeros((2, 3))
    assert np.allclose(kl_divergence(zeros, zeros).numpy(), 0.0)


def test_model_shapes():
    x = np.random.default_rng(0).normal(size=(8, N_INPUTS)).astype(np.float32)
    ae = build_autoencoder()
    assert ae(x).shape == (8, N_INPUTS)
    assert [layer.units for layer in ae.layers if hasattr(layer, "units")] == [32, 16, 3, 16, 32, 57]
    vae, encoder = build_vae(beta=0.5)
    mu, log_var = encoder(x)
    assert mu.shape == (8, 3) and log_var.shape == (8, 3)
    assert np.allclose(vae(x, training=False).numpy(), vae(x, training=False).numpy())
