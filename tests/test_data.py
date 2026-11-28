import numpy as np

from ad.data import INPUT_MAX, N_INPUTS, clean_features, fit_pt_scaler, hardware_inputs, packed_targets, presence_mask, split_indices
from ad.metrics import (best_by_tail, efficiency_above, kl_poly_score, kl_score, mu2_score, rz_score, threshold_at_fpr,
                        tpr_at_fpr)


def synthetic_particles(n_events=6, seed=0):
    """Random events with MET, one electron, one jet, and a zero-pT jet carrying a stray phi."""
    rng = np.random.default_rng(seed)
    particles = np.zeros((n_events, 19, 4))
    particles[:, 0] = np.column_stack([rng.uniform(5, 50, n_events), np.zeros(n_events), rng.uniform(-3, 3, n_events), np.ones(n_events)])
    particles[:, 1] = np.column_stack([rng.uniform(23, 80, n_events), rng.uniform(-2.9, 2.9, n_events), rng.uniform(-3, 3, n_events), 2 * np.ones(n_events)])
    particles[:, 9] = np.column_stack([rng.uniform(15, 200, n_events), rng.uniform(-3.9, 3.9, n_events), rng.uniform(-3, 3, n_events), 4 * np.ones(n_events)])
    particles[:, 10] = [0.0, 0.0, 1.7, 4.0]
    return particles


def test_clean_features_drops_type_and_zeroes_empty_slots():
    features = clean_features(synthetic_particles())
    assert features.shape == (6, 19, 3)
    assert features.dtype == np.float32
    assert np.all(features[:, 10] == 0)
    assert np.all(features[:, 2:9] == 0)
    assert np.all(features[:, 1, 0] > 0)


def test_presence_mask_marks_real_entries_only():
    mask = presence_mask(clean_features(synthetic_particles()))
    assert np.all(mask[:, 0] == [1, 0, 1])
    assert np.all(mask[:, 1] == 1)
    assert mask[:, 10].sum() == 0


def test_split_indices_are_disjoint_and_complete():
    train, val, test = split_indices(1000, seed=3)
    assert (len(train), len(val), len(test)) == (500, 100, 400)
    assert len(np.unique(np.concatenate([train, val, test]))) == 1000
    again = split_indices(1000, seed=3)
    assert np.array_equal(train, again[0])


def test_pt_scaler_ignores_padding():
    features = np.zeros((4, 19, 3), dtype=np.float32)
    features[:, 1, 0] = [10.0, 20.0, 0.0, 0.0]
    mean, std = fit_pt_scaler(features)
    assert np.isclose(mean[1], 15.0)
    assert np.isclose(std[1], 5.0)
    assert std[5] == 1.0


def test_packed_targets_layout():
    features = clean_features(synthetic_particles())
    mean, std = fit_pt_scaler(features)
    packed = packed_targets(features, mean, std)
    target, mask = packed[:, :N_INPUTS].reshape(-1, 19, 3), packed[:, N_INPUTS:].reshape(-1, 19, 3)
    assert packed.shape == (6, 2 * N_INPUTS)
    assert np.allclose(target[:, 1, 0].mean(), 0.0, atol=1e-5)
    assert np.allclose(target[:, 1, 1:], features[:, 1, 1:])
    assert np.all(target[mask == 0] == 0)


def test_latent_scores():
    mu = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    log_var = np.zeros_like(mu)
    assert np.allclose(kl_score(mu, log_var), [0.0, 2.5])
    assert np.allclose(rz_score(mu, np.log(4.0) * np.ones_like(mu)), [0.0, 1.25])
    assert np.allclose(mu2_score(mu), [0.0, 5.0])


def test_tpr_at_fpr_on_separated_scores():
    background = np.arange(100000, dtype=float)
    signal = np.array([99999.5, 99998.0, 5.0, 1.0])
    tpr, threshold = tpr_at_fpr(background, signal, 1e-5)
    assert threshold > 99998.0
    assert tpr == 0.25


def test_hardware_inputs_scale_and_clip_pt_only():
    features = clean_features(synthetic_particles())
    features[0, 9, 0] = 5000.0
    inputs = hardware_inputs(features).reshape(-1, 19, 3)
    assert inputs.shape == (6, 19, 3)
    assert np.isclose(inputs[1, 1, 0], features[1, 1, 0] / 256.0)
    assert inputs[0, 9, 0] == INPUT_MAX
    assert INPUT_MAX == 8.0 - 2.0 ** -12
    assert np.array_equal(inputs[:, :, 1:], features[:, :, 1:])


def test_threshold_and_efficiency_with_ties():
    background = np.array([0.0] * 95 + [1.0, 2.0, 3.0, 4.0, 5.0])
    threshold = threshold_at_fpr(background, 0.02)
    assert 3.0 <= threshold < 4.0
    assert efficiency_above(background, threshold) == 0.02
    assert efficiency_above(np.zeros(10), threshold_at_fpr(np.zeros(100), 0.01)) == 0.0


def test_best_by_tail_uses_1e4_as_tiebreak():
    candidates = [(0.1, 0.5, 1.0), (0.5, 0.7, 2.0), (0.8, 0.7, 3.0)]
    assert best_by_tail(candidates)[0] == 0.8


def test_kl_poly_matches_kl_for_small_log_variance():
    mu = np.array([[0.5, -1.0, 0.0], [0.0, 0.0, 0.0]])
    small = np.full_like(mu, 0.01)
    assert np.allclose(kl_poly_score(mu, np.zeros_like(mu)), kl_score(mu, np.zeros_like(mu)))
    assert np.allclose(kl_poly_score(mu, small), kl_score(mu, small), rtol=1e-3, atol=1e-6)
