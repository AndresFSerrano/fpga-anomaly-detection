import sys

import numpy as np

from ad.board import N_IN_WORDS, tile_events
from board.mock_pynq import open_mock
from board.run_board import pl_checks, reset_dma, run_batch

FAKE_BENCH = """import sys
import numpy as np
n, threshold = int(sys.argv[3]), int(sys.argv[4])
words = np.fromfile(sys.argv[2], dtype=np.uint64)[:n * 15].reshape(n, 15)
fire = (words[:, 0] & np.uint64(0xFFFFFFFF)) > (np.uint64(threshold) << np.uint64(2))
second = (words[:, 2] & np.uint64(2 ** 63 - 1)) | (fire.astype(np.uint64) << np.uint64(63))
out = np.column_stack([words[:, 1], second])
FLIP
out.tofile(sys.argv[5])
print(f"check,arm,{n},{int(fire.sum())},0.0")
"""


def fake_payload(n_events, threshold, seed=7):
    inputs = np.random.default_rng(seed).integers(0, 2 ** 63, size=(n_events, N_IN_WORDS), dtype=np.uint64)
    scores = inputs[:, 0] & np.uint64(0xFFFFFFFF)
    fire = scores > (np.uint64(threshold) << np.uint64(2))
    second = (inputs[:, 2] & np.uint64(2 ** 63 - 1)) | (fire.astype(np.uint64) << np.uint64(63))
    return inputs, np.column_stack([inputs[:, 1], second]), scores


def mock_hardware(tmp_path, flip, largest):
    script = tmp_path / "fake_bench.py"
    script.write_text(FAKE_BENCH.replace("FLIP", flip))
    return open_mock([sys.executable, script], tmp_path / "mock", largest)[0]


def test_board_program_passes_on_a_faithful_mock(tmp_path):
    threshold = 2 ** 29
    inputs, expected, scores = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "", 64)
    hardware["in_buf"][:] = tile_events(inputs, 64)
    reset_dma(hardware)
    elapsed, n_triggered = run_batch(hardware, 64, threshold)
    assert elapsed > 0 and n_triggered == int((tile_events(expected, 64)[:, 1] >> np.uint64(63)).sum())
    manifest = {"thresholds": {"1e-5": {"register_code": threshold}, "1e-4": {"register_code": threshold // 2}}}
    checks = pl_checks(hardware, manifest, {"expected": expected, "scores": scores}, [1, 16, 64], threshold)
    assert [check["n_events"] for check in checks] == [1, 16, 64, 40, 40, 40, 40]
    assert all(check["ok"] for check in checks)
    assert hardware["mock"].batches == 8


def test_board_program_reports_a_flipped_bit(tmp_path):
    threshold = 2 ** 29
    inputs, expected, scores = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "if n > 3: out[3, 0] ^= np.uint64(1)", 64)
    hardware["in_buf"][:] = tile_events(inputs, 64)
    reset_dma(hardware)
    checks = pl_checks(hardware, {"thresholds": {}}, {"expected": expected, "scores": scores}, [1, 16], threshold)
    assert checks[0]["ok"] and not checks[1]["ok"]
    assert checks[1]["first_mismatch"] == 3 and checks[1]["mu_mismatches"] == 1
