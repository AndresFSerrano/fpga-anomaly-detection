from pathlib import Path

import numpy as np
import pytest

from ad.board import (DMA_BASE, GAP_COLUMNS, N_IN_WORDS, N_OUT_WORDS, PROBE_BASE, PROBE_DONE, PROBE_GAP_REVISION,
                      PROBE_VLNV, TRIGGER_BASE, compare_outputs, count_triggers, fabric_from_readings, find_ip, gap_fit,
                      hwh_address_map, hwh_parameters, linear_fit, max_events, pl_estimate_us, score_codes, signed,
                      tile_events, unpack_inputs, unpack_outputs, with_threshold)
from ad.hls import output_words, pack_words, poly_score, quantize_fixed, score_code, to_raw

ROOT = Path(__file__).resolve().parents[1]
OVERLAYS = ["overlay", "overlay_student", "overlay_student_bram"]


def latent(n, seed):
    rng = np.random.default_rng(seed)
    mu = quantize_fixed(rng.uniform(-1.0, 1.0, size=(n, 3)), 16, 1)
    log_var = quantize_fixed(rng.uniform(-1.0, 1.0, size=(n, 3)), 16, 1)
    return mu, log_var


def words_for(mu, log_var, threshold_code):
    first, second, fire = output_words(mu, log_var, threshold_code)
    return np.column_stack([first, second]), fire


def test_signed_codes():
    assert signed(np.array([0, 1, 32767, 32768, 65535])).tolist() == [0, 1, 32767, -32768, -1]


def test_unpack_inputs_inverts_pack_words():
    x = quantize_fixed(np.random.default_rng(1).uniform(-8.0, 8.0, size=(5, 57)), 16, 4)
    words = pack_words(to_raw(x, 16, 4))
    assert words.shape == (5, 15)
    assert np.array_equal(unpack_inputs(words), x)


def test_unpack_outputs_reads_back_every_field():
    mu, log_var = latent(64, 2)
    words, fire = words_for(mu, log_var, threshold_code=2 ** 28)
    fields = unpack_outputs(words)
    assert np.array_equal(fields["mu"], np.round(mu * 2 ** 15))
    assert np.array_equal(fields["log_var"], np.round(log_var * 2 ** 15))
    assert np.array_equal(fields["score"], score_code(poly_score(mu, log_var), 29).astype(np.int64))
    assert np.array_equal(fields["trigger"], fire)


def test_compare_outputs_names_the_field_that_differs():
    mu, log_var = latent(8, 3)
    words, _ = words_for(mu, log_var, threshold_code=2 ** 28)
    assert compare_outputs(words, words)["bit_exact"]
    broken = words.copy()
    broken[2, 0] ^= np.uint64(1)
    broken[5, 1] ^= np.uint64(1) << np.uint64(40)
    broken[6, 1] ^= np.uint64(1) << np.uint64(63)
    result = compare_outputs(broken, words)
    assert not result["bit_exact"] and result["events_bit_exact"] == 5 and result["first_mismatch"] == 2
    assert (result["mu_mismatches"], result["score_mismatches"], result["trigger_mismatches"]) == (1, 1, 1)
    assert result["log_var_mismatches"] == 0
    with pytest.raises(ValueError):
        compare_outputs(words[:4], words)


def test_with_threshold_reproduces_output_words_at_any_threshold():
    mu, log_var = latent(256, 4)
    base, _ = words_for(mu, log_var, threshold_code=0)
    scores = score_codes(poly_score(mu, log_var))
    exact = int(scores[0])
    for code in [0, 2 ** 26, 2 ** 29, exact // 4, exact // 4 - 1, exact // 4 + 1, 2 ** 32 - 1]:
        wanted, fire = words_for(mu, log_var, code)
        assert np.array_equal(with_threshold(base, scores, code), wanted)
        assert count_triggers(wanted) == int(fire.sum())


def test_score_codes_are_exact_for_16_bit_latents():
    mu, log_var = latent(32, 5)
    exact = (np.round(mu * 2 ** 15).astype(np.int64) ** 2 * 2 + np.round(log_var * 2 ** 15).astype(np.int64) ** 2).sum(axis=1)
    assert np.array_equal(score_codes(poly_score(mu, log_var)).astype(np.int64), exact)


def test_tile_events_and_dma_limit():
    rows = np.arange(6).reshape(3, 2)
    assert tile_events(rows, 7)[:, 0].tolist() == [0, 2, 4, 0, 2, 4, 0]
    assert tile_events(rows, 2).shape == (2, 2)
    assert max_events() == (2 ** 26 - 1) // 120


def test_pl_estimate_and_linear_fit():
    assert pl_estimate_us(1, 181, 160) == pytest.approx(1.81)
    assert pl_estimate_us(65536, 181, 160) == pytest.approx((181 + 65535 * 160) / 100.0)
    n = np.array([1, 16, 256, 4096])
    slope, intercept = linear_fit(n, 1.6 * n + 12.0)
    assert slope == pytest.approx(1.6) and intercept == pytest.approx(12.0)


def test_gap_fit_gives_the_interval_and_the_single_event_gap():
    n = np.array([1, 2, 4, 16, 256, 2048])
    interval, latency = gap_fit(n, 19 + (n - 1) * 1)
    assert interval == pytest.approx(1.0) and latency == pytest.approx(19.0)
    interval, latency = gap_fit(n, 25 + (n - 1) * 15)
    assert interval == pytest.approx(15.0) and latency == pytest.approx(25.0)


def probe_reading(first, last, n_events, low=179, high=181, status=PROBE_DONE, gap=19, last_in=None):
    return {"status": status, "first_out": first, "last_out": last, "in_beats": n_events * N_IN_WORDS,
            "out_beats": n_events * N_OUT_WORDS, "min_interval": low, "max_interval": high, "gap": gap,
            "last_in": n_events * N_IN_WORDS - 1 if last_in is None else last_in}


def test_fabric_columns_take_upper_medians_and_check_every_beat():
    readings = [probe_reading(230, 3000, 16), probe_reading(228, 2990, 16, 178, 180), probe_reading(240, 3010, 16),
                probe_reading(231, 2995, 16)]
    assert fabric_from_readings(readings, 16, 100.0) == {
        "fabric_first_cycles": 231, "fabric_batch_cycles": 3000, "fabric_first_us": 2.31, "fabric_batch_us": 30.0,
        "fabric_interval_min": 178, "fabric_interval_max": 181, "fabric_beats_ok": True,
        **dict.fromkeys(GAP_COLUMNS)}
    assert not fabric_from_readings(readings + [probe_reading(230, 3000, 15)], 16, 100.0)["fabric_beats_ok"]
    assert not fabric_from_readings([probe_reading(230, 3000, 16, status=1)], 16, 100.0)["fabric_beats_ok"]
    single = fabric_from_readings([probe_reading(230, 231, 1, 2 ** 32 - 1, 0)], 1, 100.0)
    assert single["fabric_interval_min"] is None and single["fabric_interval_max"] is None and single["fabric_beats_ok"]


def test_gap_columns_read_the_register_as_signed_cycles():
    readings = [probe_reading(250, 300, 16, gap=34), probe_reading(250, 300, 16, gap=35, last_in=241),
                probe_reading(250, 300, 16, gap=34)]
    columns = fabric_from_readings(readings, 16, 100.0, gap=True)
    assert [columns[name] for name in GAP_COLUMNS] == [34, 34, 35, 239]
    streaming = fabric_from_readings([probe_reading(20, 40, 2, gap=2 ** 32 - 9)], 2, 100.0, gap=True)
    assert streaming["fabric_gap_cycles"] == streaming["fabric_gap_min"] == -9


def test_find_ip_picks_the_core_by_type():
    ip_dict = {"axi_dma_0": {"phys_addr": DMA_BASE, "type": "xilinx.com:ip:axi_dma:7.1"},
               "trigger": {"phys_addr": TRIGGER_BASE, "type": "user:hls:anomaly_trigger:1.0"},
               "probe": {"phys_addr": PROBE_BASE, "type": "xilinx.com:module_ref:axis_probe:1.0"}}
    assert find_ip(ip_dict, "user:hls:anomaly_trigger:") == ("trigger", TRIGGER_BASE)
    assert find_ip(ip_dict, PROBE_VLNV) == ("probe", PROBE_BASE)
    with pytest.raises(LookupError):
        find_ip(ip_dict, "xilinx.com:ip:axi_gpio:")


def test_hwh_parsing_on_a_minimal_file(tmp_path):
    path = tmp_path / "mini.hwh"
    path.write_text(
        '<EDKSYSTEM><MODULES>'
        '<MODULE INSTANCE="ps7" MODTYPE="processing_system7" VLNV="xilinx.com:ip:processing_system7:5.5">'
        '<PARAMETERS><PARAMETER NAME="PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ" VALUE="100.000000"/></PARAMETERS>'
        '<MEMORYMAP><MEMRANGE BASEVALUE="0x40400000" HIGHVALUE="0x4040FFFF" INSTANCE="axi_dma_0" MEMTYPE="REGISTER"/>'
        '<MEMRANGE BASEVALUE="0x00000000" HIGHVALUE="0x1FFFFFFF" INSTANCE="ps7" MEMTYPE="MEMORY"/></MEMORYMAP></MODULE>'
        '<MODULE INSTANCE="axi_dma_0" MODTYPE="axi_dma" VLNV="xilinx.com:ip:axi_dma:7.1"><PARAMETERS/></MODULE>'
        '</MODULES></EDKSYSTEM>')
    assert hwh_address_map(path) == {"axi_dma_0": (0x40400000, 0x4040FFFF, "xilinx.com:ip:axi_dma:7.1")}
    assert hwh_parameters(path, "ps7")["PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ"] == "100.000000"


@pytest.mark.parametrize("overlay", OVERLAYS)
def test_overlay_address_map_matches_the_board_program(overlay):
    hwh = ROOT / overlay / "anomaly_trigger.hwh"
    if not hwh.exists():
        pytest.skip(f"{overlay} not built")
    addresses = {vlnv.rsplit(":", 1)[0]: (base, high) for base, high, vlnv in hwh_address_map(hwh).values()}
    assert addresses["xilinx.com:ip:axi_dma"] == (DMA_BASE, DMA_BASE + 0xFFFF)
    assert addresses["user:hls:anomaly_trigger"] == (TRIGGER_BASE, TRIGGER_BASE + 0xFFFF)
    assert addresses[PROBE_VLNV.rstrip(":")] == (PROBE_BASE, PROBE_BASE + 0xFFFF)
    probe = hwh_parameters(hwh, "probe")
    assert probe["OUT_WORDS"] == str(N_OUT_WORDS)
    if overlay == "overlay_student_bram":
        assert probe["REVISION"] == str(PROBE_GAP_REVISION)
    ps = hwh_parameters(hwh, "ps7")
    assert ps["PCW_S_AXI_HP0_DATA_WIDTH"] == "64" and ps["PCW_IOPLL_CTRL_FBDIV"] == "20"
    divisor = int(ps["PCW_FCLK0_PERIPHERAL_DIVISOR0"]) * int(ps["PCW_FCLK0_PERIPHERAL_DIVISOR1"])
    assert float(ps["PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ"]) == pytest.approx(1000.0 / divisor, abs=1e-3)
    assert float(ps["PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ"]) <= 100.0
    dma = hwh_parameters(hwh, "axi_dma_0")
    assert dma["c_sg_length_width"] == "26" and dma["c_include_sg"] == "0"
    assert dma["c_m_axis_mm2s_tdata_width"] == "64" and dma["c_s_axis_s2mm_tdata_width"] == "64"
