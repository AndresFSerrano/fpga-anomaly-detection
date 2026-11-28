import numpy as np

from ad.metrics import lsb_histogram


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
