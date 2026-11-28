import numpy as np

from ad.metrics import bootstrap_tail, lsb_histogram


def test_lsb_histogram_counts_worst_output_per_event():
    lsb = 2.0 ** -15
    reference = np.zeros((5, 6))
    candidate = np.zeros((5, 6))
    candidate[1, 2] = lsb
    candidate[2, 0] = -3 * lsb
    candidate[3, 5] = 16 * lsb
    candidate[4, 4] = 48 * lsb
    candidate[4, 1] = 2 * lsb
    assert lsb_histogram(reference, candidate, lsb).tolist() == [1, 1, 1, 1, 1]


def test_lsb_histogram_all_exact():
    values = np.random.default_rng(0).normal(size=(100, 6))
    assert lsb_histogram(values, values.copy(), 2.0 ** -15).tolist() == [100, 0, 0, 0, 0]


def test_bootstrap_tail_is_reproducible_and_brackets_the_true_efficiency():
    rng = np.random.default_rng(1)
    background = rng.normal(size=200000)
    signals = {"shifted": rng.normal(loc=3.0, size=20000)}
    first = bootstrap_tail(background, signals, 1e-3, n_resamples=50, seed=7)
    second = bootstrap_tail(background, signals, 1e-3, n_resamples=50, seed=7)
    assert np.array_equal(first["shifted"], second["shifted"])
    expected = np.mean(signals["shifted"] > np.quantile(background, 1.0 - 1e-3))
    low, high = np.percentile(first["shifted"], [2.5, 97.5])
    assert low <= expected <= high
