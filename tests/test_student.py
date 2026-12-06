import json
import re
from argparse import Namespace
from pathlib import Path

import numpy as np
from tensorflow import keras

from ad.board import score_codes, unpack_outputs, with_threshold
from ad.data import N_INPUTS
from ad.hls import quantize_fixed, quantize_relu
from ad.quantized import quantized_custom_objects
from ad.student import (INPUT_SHIFTS, build_student, describe, input_shifts, log_score_target, student_forward,
                        student_inputs, student_output_words, student_precisions, student_score, teacher_equivalent)
from convert_bram import hierarchy_cells, loop_summary
from convert_hls import load_encoder
from convert_student import cosim_summary, event_loop
from distill import tail_correlation, tail_weights
from prepare_board import BRAM_SIZES, SIZES, design_defaults, expected_outputs


def board_x(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-4.0, 4.0, size=(n, N_INPUTS))
    x[:, ::3] = rng.uniform(0.0, 8.0, size=(n, N_INPUTS // 3))
    return quantize_fixed(x, 16, 4)


def test_quantize_relu_rounds_half_to_even_and_saturates():
    lsb = 2.0 ** -6
    values = np.array([-1.0, 0.5 * lsb, 1.5 * lsb, 100.0])
    assert np.array_equal(quantize_relu(values, 10, 4), [0.0, 0.0, 2 * lsb, 16.0 - lsb])


def test_input_shifts_are_the_teacher_input_batchnorm_in_powers_of_two():
    teacher = load_encoder(Path(__file__).resolve().parents[1] / "models" / "vae_encoder_ptq12.h5")
    assert input_shifts(teacher) == INPUT_SHIFTS
    for wrapper in ["student", "student_bram"]:
        header = (Path(__file__).resolve().parents[1] / "hls" / wrapper / "anomaly_trigger.h").read_text()
        table = re.search(r"INPUT_SHIFT\[N_INPUTS\] = \{([^}]*)\}", header).group(1)
        assert tuple(int(value) for value in table.split(",")) == INPUT_SHIFTS


def test_student_inputs_shift_truncate_and_saturate_onto_the_student_grid():
    x = np.zeros((1, N_INPUTS))
    x[0, :3] = [0.1500244140625, -0.0009765625, 3.1416015625]
    x[0, 12] = 0.0302734375
    x[0, 24] = 7.999755859375
    result = student_inputs(x)
    assert result[0, 0] == np.floor(0.1500244140625 * 8 * 64) / 64
    assert result[0, 1] == np.floor(-0.0009765625 * 32 * 64) / 64 == -2.0 ** -6 * 2
    assert result[0, 2] == np.floor(3.1416015625 / 2 * 64) / 64
    assert result[0, 12] == np.floor(0.0302734375 * 8192 * 64) / 64 == 248.0
    assert result[0, 24] == 512.0 - 2.0 ** -6
    grid = student_inputs(board_x(64, 1)) * 64
    assert np.array_equal(grid, np.round(grid)) and grid.min() >= -2 ** 15 and grid.max() <= 2 ** 15 - 1


def test_log_score_target_stays_inside_the_score_register_and_inverts():
    scores = np.array([0.0, 2.0 ** -30, 2.0 ** -26, 1.07e-4, 2.25])
    target = log_score_target(scores)
    assert target[0] == target[1] == target[2] == 0.0
    assert 0.0 < target[3] < target[4] < 4.0
    assert np.allclose(teacher_equivalent(target[2:]), scores[2:])


def test_student_reference_matches_qkeras_and_saves(tmp_path):
    keras.utils.set_random_seed(3)
    model = build_student([8], 6, 8)
    assert [layer.name for layer in model.layers] == ["inputs", "fc1", "relu1", "out", "out_q"]
    x = student_inputs(board_x(256, 2)).astype(np.float32)
    reference = student_forward(model, x)
    keras_y = model.predict(x, verbose=0)[:, 0]
    assert np.mean(reference == keras_y) > 0.95
    assert np.array_equal(reference * 2 ** 13, np.round(reference * 2 ** 13))
    path = tmp_path / "student.h5"
    model.save(path)
    loaded = keras.models.load_model(path, custom_objects=quantized_custom_objects(), compile=False)
    assert np.array_equal(student_forward(loaded, x), reference)
    assert describe([32, 8], 6, 10) == "57-32-8-1 w6 a10"


def test_student_precisions_keep_dense_sums_exact():
    precisions = student_precisions(build_student([16, 8], 8, 10))
    assert precisions["inputs"]["result"] == "fixed<16,10,TRN,SAT>"
    assert precisions["fc1"]["weight"] == "fixed<8,2>" and precisions["fc1"]["bias"] == "fixed<12,4>"
    assert precisions["fc1"]["accum"] == precisions["fc1"]["result"] == precisions["fc1_linear"]["result"] == "fixed<29,17>"
    assert precisions["relu1"]["result"] == "ufixed<10,4,RND_CONV,SAT>"
    assert precisions["fc2"]["accum"] == "fixed<23,11>"
    assert precisions["out"]["accum"] == "fixed<22,10>"
    assert precisions["out_q"]["result"] == "fixed<16,3,RND_CONV,SAT>"


def test_student_output_words_follow_the_teacher_layout():
    y = np.array([-0.5, 0.0, 1.5, 3.9998779296875, 1.25])
    threshold_code = int(1.25 * 2 ** 30)
    first, second, fire = student_output_words(y, threshold_code)
    assert not first.any()
    assert fire.tolist() == [False, False, True, True, False]
    words = np.column_stack([first, second])
    fields = unpack_outputs(words)
    assert np.array_equal(fields["score"], np.floor(student_score(y) * 2 ** 29).astype(np.int64))
    assert not fields["mu"].any() and not fields["log_var"].any()
    scores = score_codes(student_score(y))
    for code in [0, threshold_code, threshold_code - 1, 2 ** 32 - 1]:
        assert np.array_equal(with_threshold(words, scores, code), np.column_stack(student_output_words(y, code)[:2]))


def fake_student_emulation(x, y):
    y[0] = quantize_fixed(np.sum(x[::3]) / 64.0 - 0.5, 16, 3)


def test_expected_outputs_of_the_student_design():
    x = board_x(32, 4)
    expected, scores, fire = expected_outputs("student", fake_student_emulation, x, 2 ** 29)
    y = quantize_fixed(np.sum(student_inputs(x)[:, ::3], axis=1) / 64.0 - 0.5, 16, 3)
    first, second, wanted = student_output_words(y, 2 ** 29)
    assert np.array_equal(expected, np.column_stack([first, second])) and np.array_equal(fire, wanted)
    assert np.array_equal(scores, score_codes(student_score(y)))


def test_design_defaults_point_the_student_payload_at_the_chosen_student(tmp_path):
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({"chosen": "s16"}))
    keys = ["encoder_dir", "project", "vectors", "thresholds", "overlay", "out"]
    student = design_defaults(Namespace(design="student", student=None, choice=str(choice), **dict.fromkeys(keys)))
    assert student.encoder_dir == "build/hls4ml_student/s16" and student.project == "anomaly_student"
    assert student.vectors == "build/hls4ml_student/s16/vectors.txt" and student.overlay == "overlay_student"
    assert student.folder == "anomaly-z1-student" and student.out == "build/board_payload_student"
    assert student.network == "student" and student.sizes == SIZES and student.max_events is None
    teacher = design_defaults(Namespace(design="teacher", student=None, choice=str(choice),
                                        **{**dict.fromkeys(keys), "out": "elsewhere"}))
    assert teacher.encoder_dir == "build/hls4ml_encoder" and teacher.folder == "anomaly-z1" and teacher.out == "elsewhere"
    assert teacher.network == "teacher"


def test_design_defaults_of_the_bram_fed_student(tmp_path):
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({"chosen": "s16"}))
    keys = ["encoder_dir", "project", "vectors", "thresholds", "overlay", "out"]
    bram = design_defaults(Namespace(design="student_bram", student=None, choice=str(choice), **dict.fromkeys(keys)))
    assert bram.student == "s16" and bram.network == "student" and bram.project == "anomaly_student"
    assert bram.encoder_dir == "build/hls4ml_student/s16" and bram.vectors == "build/hls4ml_student/s16/vectors.txt"
    assert bram.thresholds == "results/stage5/thresholds.json" and bram.wrapper == "hls/student_bram"
    assert bram.overlay == "overlay_student_bram" and bram.out == "build/board_payload_student_bram"
    assert bram.folder == "anomaly-z1-student-bram" and bram.sizes == BRAM_SIZES == [1, 2, 4, 16, 256, 2048]
    assert bram.max_events == 2048 and max(bram.sizes) <= bram.max_events


def test_tail_weights_and_tail_correlation():
    target = np.linspace(0.0, 1.0, 1001)
    weights = tail_weights(target, 0.9905, 10.0)
    assert weights.dtype == np.float32 and weights.sum() == 991 + 10 * 10
    output = target.copy()
    output[:850] = 0.0
    assert np.isclose(tail_correlation(output, target, 0.9), 1.0)
    assert np.isclose(tail_correlation(-output, target, 0.9), -1.0)


def test_cosim_and_event_loop_parsers(tmp_path):
    report = tmp_path / "cosim.rpt"
    report.write_text("|      VHDL|        NA|             NA|             NA|             NA|  NA|  NA|  NA|  NA|\n"
                      "|   Verilog|      Pass|           1985|           1985|           1985|  NA|  NA|  NA|  1985|\n")
    assert cosim_summary(report) == {"cosim_status": "Pass", "cosim_latency_cycles": 1985}
    xml = tmp_path / "anomaly_trigger_Pipeline_VITIS_LOOP_14_1_csynth.xml"
    xml.write_text("<profile><PerformanceEstimates><SummaryOfLoopLatency><VITIS_LOOP_14_1><TripCount>undef</TripCount>"
                   "<PipelineII>15</PipelineII><PipelineDepth>27</PipelineDepth></VITIS_LOOP_14_1></SummaryOfLoopLatency>"
                   "</PerformanceEstimates></profile>")
    assert event_loop(tmp_path) == {"event_interval_cycles": 15, "event_iteration_latency_cycles": 27}


def test_bram_loop_and_hierarchy_parsers(tmp_path):
    (tmp_path / "anomaly_trigger_Pipeline_run_csynth.xml").write_text(
        "<profile><PerformanceEstimates><SummaryOfOverallLatency><Best-caseLatency>16</Best-caseLatency>"
        "<Worst-caseLatency>2063</Worst-caseLatency></SummaryOfOverallLatency><SummaryOfLoopLatency><run>"
        "<TripCount><range><min>1</min><max>2048</max></range></TripCount>"
        "<Latency><range><min>14</min><max>2061</max></range></Latency>"
        "<PipelineII>1</PipelineII><PipelineDepth>15</PipelineDepth></run></SummaryOfLoopLatency>"
        "</PerformanceEstimates></profile>")
    assert loop_summary(tmp_path, "run") == {"ii_cycles": 1, "iteration_latency_cycles": 15, "trip_count": [1, 2048],
                                             "loop_latency_cycles": [14, 2061], "call_latency_cycles": [16, 2063]}
    report = tmp_path / "hier.rpt"
    report.write_text("| bd_wrapper | (top) | 30000 | 29000 | 16 | 278 | 25000 | 61 | 2 | 63 |\n"
                      "|     trigger          |          bd_trigger_0 |      27000 |      26900 |       0 |  100 | "
                      "21000 |     58 |      2 |         63 |\n")
    assert hierarchy_cells(report, "trigger") == {"ip_lut": 27000, "ip_ff": 21000, "ip_ramb36": 58, "ip_ramb18": 2,
                                                  "ip_dsp": 63}
