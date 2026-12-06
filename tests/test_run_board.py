import csv
import sys

import numpy as np
import pytest

import board.run_board as run_board
from ad.board import (DMA_BASE, GAP_COLUMNS, N_IN_WORDS, PROBE_BASE, PROBE_CLEAR, PROBE_GAP_REVISION, PROBE_ID,
                      PROBE_ID_VALUE, TRIGGER_BASE, count_triggers, fabric_from_readings, tile_events)
from board.mock_pynq import FIRST_CYCLES, GAP_CYCLES, GAP_INTERVAL_CYCLES, INTERVAL_CYCLES, open_mock
from board.run_board import (model_outputs, pl_checks, pl_timing, probe_has_gap, python_timing, read_probe, reset_dma,
                             run_batch, summarize, timing_row, write_results)

MANIFEST = {"hls": {"first_event_cycles": 202, "interval_cycles": 179}}
BRAM_MANIFEST = {"hls": {"first_event_cycles": 300, "interval_cycles": 18, "run_interval_cycles": 1,
                         "run_iteration_latency_cycles": 15, "network_latency_cycles": 10},
                 "overlay": {"probe_revision": PROBE_GAP_REVISION}}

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


def test_whole_payload_runs_in_batches_from_their_own_place_in_the_buffers(tmp_path):
    threshold = 2 ** 29
    inputs, expected, scores = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "", 40)
    hardware["in_buf"][:] = inputs
    reset_dma(hardware)
    manifest = {"thresholds": {"1e-5": {"register_code": threshold}}}
    checks = pl_checks(hardware, manifest, {"expected": expected, "scores": scores}, [1, 4, 16], threshold, chunk=16)
    assert [(check["n_events"], check["batches"]) for check in checks] == [(1, 1), (4, 1), (16, 1), (40, 3), (40, 3),
                                                                           (40, 3)]
    assert all(check["ok"] for check in checks) and max(hardware["mock"].batch_sizes) == 16
    assert checks[3]["n_triggered"] == count_triggers(expected)


def test_batches_keep_the_event_index_of_a_flipped_bit(tmp_path):
    threshold = 2 ** 29
    inputs, expected, scores = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "if n > 3: out[3, 0] ^= np.uint64(1)", 40)
    hardware["in_buf"][:] = inputs
    reset_dma(hardware)
    checks = pl_checks(hardware, {"thresholds": {}}, {"expected": expected, "scores": scores}, [1], threshold, chunk=16)
    assert checks[0]["ok"] and not checks[1]["ok"]
    assert checks[1]["first_mismatch"] == 3 and checks[1]["mu_mismatches"] == 3 and checks[1]["events_bit_exact"] == 37


def test_model_outputs_run_the_cpp_model_in_batches(tmp_path, monkeypatch):
    threshold = 2 ** 29
    inputs, expected, _ = fake_payload(40, threshold)
    sizes = []

    def fake_run_bench(binary, mode, path, n_events, code, out_path):
        words = np.fromfile(path, dtype=np.uint64).reshape(-1, N_IN_WORDS)
        sizes.append(len(words))
        fire = (words[:, 0] & np.uint64(0xFFFFFFFF)) > (np.uint64(code) << np.uint64(2))
        second = (words[:, 2] & np.uint64(2 ** 63 - 1)) | (fire.astype(np.uint64) << np.uint64(63))
        np.column_stack([words[:, 1], second]).tofile(out_path)
        return [["check", "arm", str(n_events), str(int(fire.sum())), "0"]], [], []

    monkeypatch.setattr(run_board, "run_bench", fake_run_bench)
    got, n_triggered = model_outputs("bench", inputs, threshold, 16, tmp_path)
    assert sizes == [16, 16, 8] and np.array_equal(got.reshape(-1, 2), expected)
    assert n_triggered == count_triggers(expected)


def test_board_program_reports_a_flipped_bit(tmp_path):
    threshold = 2 ** 29
    inputs, expected, scores = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "if n > 3: out[3, 0] ^= np.uint64(1)", 64)
    hardware["in_buf"][:] = tile_events(inputs, 64)
    reset_dma(hardware)
    checks = pl_checks(hardware, {"thresholds": {}}, {"expected": expected, "scores": scores}, [1, 16], threshold)
    assert checks[0]["ok"] and not checks[1]["ok"]
    assert checks[1]["first_mismatch"] == 3 and checks[1]["mu_mismatches"] == 1


def mock_batch_cycles(n_events):
    return FIRST_CYCLES + (n_events - 1) * INTERVAL_CYCLES + 1


def fake_bench_lines(expected, sizes, beats_ok):
    checks = [["check", "pl", str(n), str(count_triggers(expected[:n])), "0"] for n in sizes]
    timings = [["timing", "pl", str(n), "10", f"{5.0 + 1.79 * n:.3f}", f"{4.9 + 1.79 * n:.3f}"] for n in sizes]
    fabric = [["fabric", "pl", str(n), "10", "230", str(230 + (n - 1) * 179 + 1), str(2 ** 32 - 1 if n < 2 else 179),
               str(0 if n < 2 else 181), beats_ok, str(19 + n - 1), str(19 + n - 1), str(20 + n - 1), str(15 * n - 1)]
              for n in sizes]
    return checks, timings, fabric


def test_python_timing_clears_and_reads_the_probe(tmp_path):
    threshold = 2 ** 29
    inputs, expected, _ = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "", 64)
    hardware["in_buf"][:] = tile_events(inputs, 64)
    reset_dma(hardware)
    assert hardware["probe"].read(PROBE_ID) == PROBE_ID_VALUE
    times, readings = python_timing(hardware, 16, threshold, 0.0)
    assert len(times) == len(readings) == 3
    gap = GAP_CYCLES + 15 * GAP_INTERVAL_CYCLES
    assert readings[0] == {"status": 2, "first_out": FIRST_CYCLES, "last_out": mock_batch_cycles(16),
                           "in_beats": 16 * N_IN_WORDS, "out_beats": 32, "min_interval": INTERVAL_CYCLES,
                           "max_interval": INTERVAL_CYCLES, "gap": gap, "last_in": 16 * N_IN_WORDS - 1}
    row = timing_row("pl_python", 16, times, MANIFEST, 100.0, fabric_from_readings(readings, 16, 100.0))
    assert row["fabric_first_cycles"] == FIRST_CYCLES and row["fabric_batch_cycles"] == mock_batch_cycles(16)
    assert row["fabric_batch_us"] == round(mock_batch_cycles(16) / 100.0, 3) and row["fabric_beats_ok"]
    assert all(row[name] is None for name in GAP_COLUMNS)
    row = timing_row("pl_python", 16, times, MANIFEST, 100.0, fabric_from_readings(readings, 16, 100.0, gap=True))
    assert [row[name] for name in GAP_COLUMNS] == [gap, gap, gap, 16 * N_IN_WORDS - 1]
    hardware["probe"].write(PROBE_CLEAR, 1)
    cleared = read_probe(hardware)
    assert cleared["out_beats"] == 0 and cleared["status"] == 0 and cleared["min_interval"] == 2 ** 32 - 1
    assert cleared["gap"] == cleared["last_in"] == 0


@pytest.mark.parametrize("beats_ok", ["1", "0"])
def test_pl_timing_and_summary_carry_the_fabric_cycles(tmp_path, monkeypatch, beats_ok):
    threshold = 2 ** 29
    inputs, expected, _ = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "", 64)
    hardware["in_buf"][:] = tile_events(inputs, 64)
    reset_dma(hardware)
    sizes = [1, 16, 64]
    expected = tile_events(expected, 64)
    calls = []

    def fake_run_bench(binary, *args):
        calls.append(args)
        return fake_bench_lines(expected, sizes, beats_ok)

    monkeypatch.setattr(run_board, "run_bench", fake_run_bench)
    rows, checks = pl_timing(hardware, MANIFEST, "bench", sizes, threshold, 0.0, 100.0, expected)
    assert calls[0][:4] == ("pl", hex(DMA_BASE), hex(TRIGGER_BASE), hex(PROBE_BASE))
    python_rows = [row for row in rows if row["path"] == "pl_python"]
    c_rows = [row for row in rows if row["path"] == "pl_c"]
    assert [row["fabric_batch_cycles"] for row in python_rows] == [mock_batch_cycles(n) for n in sizes]
    assert [row["fabric_batch_cycles"] for row in c_rows] == [231, 230 + 15 * 179 + 1, 230 + 63 * 179 + 1]
    assert c_rows[0]["fabric_interval_min"] is None and c_rows[1]["fabric_interval_max"] == 181
    assert checks[-1]["path"] == "fabric_beats" and checks[-1]["ok"] == (beats_ok == "1")
    assert all(check["ok"] for check in checks[:-1])
    summary = summarize(rows, checks, {"overlay": {"fclk0_mhz": 100.0}}, MANIFEST["hls"])
    fabric = summary["fabric"]
    assert fabric["source"] == "pl_c" and fabric["first_event_cycles"] == 230 and fabric["first_event_us"] == 2.3
    assert fabric["cycles_per_event"] == 179.0 and fabric["offset_cycles"] == 52.0 and fabric["us_per_event"] == 1.79
    assert fabric["batch_cycles"][16] == 230 + 15 * 179 + 1 and fabric["interval_cycles_range"] == [179, 181]
    assert fabric["beats_ok"] == summary["all_ok"] == (beats_ok == "1")
    rows.append(timing_row("arm", 16, [1000.0], MANIFEST, 100.0))
    write_results(tmp_path / "results", rows, summary)
    with open(tmp_path / "results" / "timing.csv", newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert table[0]["fabric_batch_cycles"] == str(mock_batch_cycles(1)) and table[-1]["fabric_batch_cycles"] == ""


def test_summary_without_probe_rows_has_no_fabric_section():
    rows = [timing_row("pl_c", n, [5.0 + 1.79 * n], MANIFEST, 100.0) for n in [1, 16]]
    summary = summarize(rows, [{"ok": True}], {"overlay": {"fclk0_mhz": 100.0}}, MANIFEST["hls"])
    assert "fabric" not in summary and "gap" not in summary and summary["pl_fit"]["us_per_event"] == 1.79


def test_probe_gap_follows_the_probe_revision_of_the_overlay():
    assert probe_has_gap(BRAM_MANIFEST) and not probe_has_gap(MANIFEST)
    assert not probe_has_gap({"overlay": {"probe_revision": 1}})


def test_gap_section_fits_the_interval_and_the_single_event_gap(tmp_path, monkeypatch):
    threshold = 2 ** 29
    inputs, expected, _ = fake_payload(40, threshold)
    hardware = mock_hardware(tmp_path, "", 64)
    hardware["in_buf"][:] = tile_events(inputs, 64)
    reset_dma(hardware)
    sizes = [1, 2, 4, 16, 64]
    expected = tile_events(expected, 64)

    def fake_run_bench(binary, *args):
        return fake_bench_lines(expected, sizes, "1")

    monkeypatch.setattr(run_board, "run_bench", fake_run_bench)
    rows, checks = pl_timing(hardware, BRAM_MANIFEST, "bench", sizes, threshold, 0.0, 100.0, expected)
    python_rows = [row for row in rows if row["path"] == "pl_python"]
    c_rows = [row for row in rows if row["path"] == "pl_c"]
    assert [row["fabric_gap_cycles"] for row in python_rows] == [GAP_CYCLES + n - 1 for n in sizes]
    assert [row["fabric_gap_max"] for row in c_rows] == [20 + n - 1 for n in sizes]
    assert [row["fabric_last_in_cycles"] for row in c_rows] == [15 * n - 1 for n in sizes]
    summary = summarize(rows, checks, {"overlay": {"fclk0_mhz": 100.0}}, BRAM_MANIFEST["hls"])
    gap = summary["gap"]
    assert gap["source"] == "pl_c" and gap["gap_cycles"] == {n: 19 + n - 1 for n in sizes}
    assert gap["gap_cycles_range"][16] == [34, 35] and gap["last_in_cycles"][64] == 959
    assert gap["ii_cycles"] == 1.0 and gap["c_plus_l_cycles"] == 19.0 and gap["c_plus_l_us"] == 0.19
    assert gap["max_residual_cycles"] == 0.0 and gap["events_per_s_at_ii"] == 100000000
    assert gap["hls"] == {"run_interval_cycles": 1, "run_iteration_latency_cycles": 15, "network_latency_cycles": 10}
    write_results(tmp_path / "results", rows, summary)
    with open(tmp_path / "results" / "timing.csv", newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert table[-1]["fabric_gap_cycles"] == str(19 + 63) and table[0]["fabric_gap_cycles"] == str(GAP_CYCLES)
