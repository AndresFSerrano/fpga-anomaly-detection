import numpy as np

from ad.data import N_INPUTS
from ad.hls import (HIDDEN_INTEGER_BITS, apply_precisions, csynth_summary, integer_bits_signed, layer_precisions, output_words, pack_words,
                    pipeline_wide_multipliers, poly_score, quantize_fixed, reference_forward, score_code, to_raw, write_vectors)
from ad.models import build_vae
from ad.quantized import build_quantized_encoder, load_float_weights
from tests.test_quantized import RANGES


def test_quantize_fixed_rounds_half_to_even_and_saturates():
    lsb = 2.0 ** -12
    values = np.array([0.5 * lsb, 1.5 * lsb, 100.0, -100.0])
    assert np.array_equal(quantize_fixed(values, 16, 4), [0.0, 2 * lsb, 8.0 - lsb, -8.0])


def test_integer_bits_signed():
    assert integer_bits_signed(0.5) == 1
    assert integer_bits_signed(1.0) == 2
    assert integer_bits_signed(379.7) == 10


def test_raw_codes_and_word_packing():
    codes = to_raw(np.array([[1.0, -1.0, 0.5, 2.0 ** -12, -2.0 ** -12]]), 16, 4)
    assert codes.tolist() == [[4096, 61440, 2048, 1, 65535]]
    words = pack_words(codes)
    assert words.shape == (1, 2)
    assert int(words[0, 0]) == 4096 | (61440 << 16) | (2048 << 32) | (1 << 48)
    assert int(words[0, 1]) == 65535


def test_output_words_score_and_trigger():
    mu = np.array([[0.5, 0.0, -0.25], [0.0, 0.0, 0.0]])
    log_var = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    score = poly_score(mu, log_var)
    assert np.allclose(score, [0.5 * (0.25 + 0.0625 + 0.125), 0.0])
    first, second, fire = output_words(mu, log_var, threshold_code=2 ** 20)
    assert fire.tolist() == [True, False]
    assert int(first[0]) & 0xFFFF == 16384
    assert (int(second[0]) >> 32) & (2 ** 31 - 1) == int(score_code(score[0], 29))
    assert int(second[0]) >> 63 == 1 and int(second[1]) >> 63 == 0


def test_write_vectors_layout(tmp_path):
    x = np.zeros((3, N_INPUTS))
    mu = np.zeros((3, 3))
    path = tmp_path / "vectors.txt"
    fired = write_vectors(path, x, mu, mu, threshold_code=1)
    lines = path.read_text().splitlines()
    assert fired == 0
    assert lines[0] == "3 1"
    assert [len(line.split()) for line in lines[1:]] == [17, 17, 17]


def test_reference_forward_and_precisions_on_a_quantized_encoder():
    _, float_encoder = build_vae(1.0)
    encoder = build_quantized_encoder(12, RANGES)
    load_float_weights(float_encoder, encoder)
    x = quantize_fixed(np.random.default_rng(4).uniform(-1.0, 1.0, size=(64, N_INPUTS)), 16, 4).astype(np.float32)
    reference = reference_forward(encoder, x)
    keras_mu, keras_log_var = encoder.predict(x, verbose=0)
    assert np.mean(reference[0] == keras_mu) > 0.95 and np.mean(reference[1] == keras_log_var) > 0.95
    precisions = layer_precisions(encoder, RANGES)
    assert precisions["input_bn_q"]["result"] == "fixed<16,10,RND_CONV,SAT>"
    assert precisions["input_bn"]["result"] == precisions["input_bn_q"]["result"]
    assert precisions["enc1_act"]["param"] == "fixed<26,1>"
    assert precisions["enc1_bn"]["result"].startswith(f"fixed<{HIDDEN_INTEGER_BITS + 3 + 32},{HIDDEN_INTEGER_BITS + 3},")
    assert precisions["enc1_dense"]["accum"] == "fixed<33,16>"
    config = apply_precisions({"LayerName": {"enc1_bn": {"Precision": {"result": "auto"}}}}, precisions)
    assert config["LayerName"]["enc1_bn"]["Precision"]["result"] == precisions["enc1_bn"]["result"]


def test_csynth_summary_parses_a_minimal_report(tmp_path):
    report = tmp_path / "csynth.xml"
    report.write_text(
        "<profile><UserAssignments><TargetClockPeriod>10.00</TargetClockPeriod></UserAssignments>"
        "<PerformanceEstimates><SummaryOfTimingAnalysis><EstimatedClockPeriod>8.5</EstimatedClockPeriod></SummaryOfTimingAnalysis>"
        "<SummaryOfOverallLatency><Worst-caseLatency>355</Worst-caseLatency><Interval-max>64</Interval-max></SummaryOfOverallLatency>"
        "</PerformanceEstimates><AreaEstimates><Resources><BRAM_18K>16</BRAM_18K><DSP>60</DSP><FF>55254</FF><LUT>60755</LUT></Resources>"
        "<AvailableResources><BRAM_18K>280</BRAM_18K><DSP>220</DSP><FF>106400</FF><LUT>53200</LUT></AvailableResources></AreaEstimates></profile>")
    summary = csynth_summary(report)
    assert summary["latency_ns"] == 3550.0 and summary["interval_cycles"] == 64
    assert summary["DSP_pct"] == 27.3 and summary["LUT_pct"] == 114.2 and summary["timing_met"]


def test_report_integer_handles_undef():
    from ad.hls import report_integer
    assert report_integer("164") == 164 and report_integer("undef") is None


def test_pipeline_wide_multipliers_binds_the_batchnorm_and_leaky_relu_products(tmp_path):
    utils = tmp_path / "firmware" / "nnet_utils"
    utils.mkdir(parents=True)
    product = "CONFIG_T::template product<data_T, typename CONFIG_T::scale_t>::product(data[ires], scale[ires])"
    (utils / "nnet_batchnorm.h").write_text(f"            res[ires] = {product} +\n                        bias[ires];\n")
    (utils / "nnet_activation.h").write_text("        else\n            res[ii] = alpha * datareg;\n")
    assert pipeline_wide_multipliers(tmp_path, latency=3)
    assert pipeline_wide_multipliers(tmp_path, latency=3)
    batchnorm = (utils / "nnet_batchnorm.h").read_text()
    activation = (utils / "nnet_activation.h").read_text()
    assert batchnorm.count("BIND_OP variable=scaled op=mul impl=dsp latency=3") == 1
    assert f"auto scaled = {product};" in batchnorm and "res[ires] = scaled + bias[ires];" in batchnorm
    assert activation.count("latency=3") == 1 and "res[ii] = scaled;" in activation
