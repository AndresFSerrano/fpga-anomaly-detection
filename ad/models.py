"""Dense autoencoder and variational autoencoder with the masked reconstruction loss."""
import numpy as np
import tensorflow as tf
from tensorflow import keras

from ad.data import ETA_LIMITS, N_FEATURES, N_INPUTS, N_OBJECTS

LATENT_DIM = 3


def configure_tensorflow(seed=None):
    """Limit CPU threads to 4 intra-op and 2 inter-op, and fix the random seeds when given."""
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if seed is not None:
        keras.utils.set_random_seed(seed)


def rescale_output(output):
    """Map raw decoder outputs to (pT, eta_max * tanh, pi * tanh) per object."""
    shaped = tf.reshape(output, (-1, N_OBJECTS, N_FEATURES))
    pt = shaped[:, :, 0]
    eta = ETA_LIMITS * tf.tanh(shaped[:, :, 1])
    phi = np.pi * tf.tanh(shaped[:, :, 2])
    return tf.reshape(tf.stack([pt, eta, phi], axis=-1), (-1, N_INPUTS))


def masked_mse(packed_target, output):
    """Per-event mean of squared errors over the 57 features, zero-padded entries set to 0."""
    target = packed_target[:, :N_INPUTS]
    mask = packed_target[:, N_INPUTS:]
    error = mask * (rescale_output(output) - target)
    return tf.reduce_mean(tf.square(error), axis=-1)


def kl_divergence(mu, log_var):
    """KL divergence of N(mu, sigma) from N(0, 1), summed over latent dimensions."""
    return -0.5 * tf.reduce_sum(1.0 + log_var - tf.square(mu) - tf.exp(log_var), axis=-1)


def dense_block(x, units, name):
    """Dense layer followed by batch normalization and leaky ReLU."""
    x = keras.layers.Dense(units, name=f"{name}_dense")(x)
    x = keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    return keras.layers.LeakyReLU(name=f"{name}_act")(x)


def encoder_trunk(inputs):
    """Input batch normalization and the 32 and 16 node encoder blocks."""
    x = keras.layers.BatchNormalization(name="input_bn")(inputs)
    x = dense_block(x, 32, "enc1")
    return dense_block(x, 16, "enc2")


def decoder(latent):
    """Decoder 16 -> 32 -> 57 with a linear output layer."""
    x = dense_block(latent, 16, "dec1")
    x = dense_block(x, 32, "dec2")
    return keras.layers.Dense(N_INPUTS, name="output")(x)


def build_autoencoder():
    """Dense AE 57 -> 32 -> 16 -> 3 -> 16 -> 32 -> 57."""
    inputs = keras.Input(shape=(N_INPUTS,), name="inputs")
    latent = dense_block(encoder_trunk(inputs), LATENT_DIM, "latent")
    return keras.Model(inputs, decoder(latent), name="dense_ae")


class Sampling(keras.layers.Layer):
    """Gaussian reparameterization that adds beta * KL to the model loss; returns mu at inference."""

    def __init__(self, beta=0.01, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def call(self, inputs, training=None):
        mu, log_var = inputs
        kl = tf.reduce_mean(kl_divergence(mu, log_var))
        self.add_loss(self.beta * kl)
        self.add_metric(kl, name="kl")
        if not training:
            return mu
        return mu + tf.exp(0.5 * log_var) * tf.random.normal(tf.shape(mu))

    def get_config(self):
        return {**super().get_config(), "beta": self.beta}


def build_vae(beta):
    """Dense VAE with the AE encoder trunk, 3-dim mu and log variance heads, and the AE decoder."""
    inputs = keras.Input(shape=(N_INPUTS,), name="inputs")
    trunk = encoder_trunk(inputs)
    mu = keras.layers.Dense(LATENT_DIM, name="mu")(trunk)
    log_var = keras.layers.Dense(LATENT_DIM, name="log_var")(trunk)
    latent = Sampling(beta=beta, name="sampling")([mu, log_var])
    vae = keras.Model(inputs, decoder(latent), name="dense_vae")
    encoder = keras.Model(inputs, [mu, log_var], name="dense_vae_encoder")
    return vae, encoder


def compile_model(model, learning_rate, clipnorm, reconstruction_weight=1.0):
    """Adam with gradient norm clipping and the masked MSE weighted by reconstruction_weight."""
    optimizer = keras.optimizers.Adam(learning_rate, clipnorm=clipnorm)
    model.compile(optimizer=optimizer, loss=masked_mse, loss_weights=[reconstruction_weight])


def load_vae(path):
    """Load a saved VAE with its custom objects."""
    return keras.models.load_model(path, custom_objects={"Sampling": Sampling, "masked_mse": masked_mse}, compile=False)
