"""Stage 5 hardware: hls4ml (io_parallel, Latency, RF 1) for every student, bit-exact checks, Vitis HLS, choice and trigger IP."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from functools import partial
from pathlib import Path
from xml.etree import ElementTree

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hls4ml
import numpy as np

from ad.data import BACKGROUND_FILE, SIGNALS, load_features, load_scaler, split_indices
from ad.hls import INPUT_TYPE, apply_precisions, compile_emulation, csynth_summary, pack_words, to_raw
from ad.metrics import threshold_at_fpr, tpr_at_fpr
from ad.models import configure_tensorflow
from ad.student import student_forward, student_inputs, student_output_words, student_precisions, student_score
from convert_hls import load_encoder
from distill import board_inputs

ROOT = Path(__file__).resolve().parent
FPRS = {"1e-5": 1e-5, "1e-4": 1e-4}
RESOURCES = ["LUT", "FF", "DSP", "BRAM_18K"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", nargs="*", default=None)
    parser.add_argument("--project", default="anomaly_student")
    parser.add_argument("--output-root", default="build/hls4ml_student")
    parser.add_argument("--hls-root", default="build/hls")
    parser.add_argument("--max-pct", type=float, default=80.0)
    parser.add_argument("--vector-group", type=int, default=32)
    parser.add_argument("--skip-hls", action="store_true")
    parser.add_argument("--reuse-hls", action="store_true")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results/stage5")
    parser.add_argument("--overlay", default="overlay_student")
    parser.add_argument("--vivado-tag", default="student_100_probe")
    return parser.parse_args()


def convert_student(model, output_dir, project):
    """Fully parallel hls4ml model of a student with explicit precisions, and its compiled emulation."""
    config = hls4ml.utils.config_from_keras_model(model, granularity="name", backend="Vitis")
    config["Model"]["Strategy"] = "Latency"
    config["Model"]["ReuseFactor"] = 1
    for layer in config["LayerName"].values():
        layer["ReuseFactor"] = 1
        layer["Trace"] = False
    apply_precisions(config, student_precisions(model))
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(output_dir), project_name=project, backend="Vitis",
        part="xc7z020clg400-1", clock_period=10, io_type="io_parallel")
    hls_model.compile = partial(compile_emulation, hls_model)
    hls_model.compile()
    return hls_model, config


def emulated(hls_model, x, chunk=200000):
    """Student output of the hls4ml C++ emulation, in chunks."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    return np.concatenate([np.asarray(hls_model.predict(x[start:start + chunk]), dtype=np.float64).reshape(-1)
                           for start in range(0, len(x), chunk)])


def thresholds_for(background):
    """Score threshold and threshold register code at each FPR of the test background."""
    return {key: {"score": threshold_at_fpr(background, fpr),
                  "register_code": int(np.floor(threshold_at_fpr(background, fpr) * 2.0 ** 30))}
            for key, fpr in FPRS.items()}


def write_student_vectors(path, x, y, threshold_code):
    """Testbench vectors in the teacher format: header, then 15 input and 2 output words per event."""
    inputs = pack_words(to_raw(x, *INPUT_TYPE))
    first, second, fire = student_output_words(y, threshold_code)
    lines = [f"{len(x)} {threshold_code}"]
    for index in range(len(x)):
        words = " ".join(f"{int(word):x}" for word in inputs[index])
        lines.append(f"{words} {int(first[index]):x} {int(second[index]):x}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(fire.sum())


def run_hls(*arguments):
    """Vitis HLS through hls/run_hls.bat, which runs it at below-normal priority; raises when it fails."""
    result = subprocess.run(["cmd", "/c", str(ROOT / "hls" / "run_hls.bat"), *arguments], cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"run_hls.bat {' '.join(arguments)} failed with {result.returncode}")


def report_dir(hls_root, name, top):
    """csynth report folder of one Vitis HLS project."""
    return Path(hls_root) / f"student_{name}" / f"{top}_prj" / "solution1" / "syn" / "report"


def cosim_summary(path):
    """Status and total latency in cycles of the Verilog row of a Vitis HLS cosim report."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] == "Verilog":
            return {"cosim_status": cells[1], "cosim_latency_cycles": int(cells[4])}
    raise ValueError(f"no Verilog row in {path}")


def event_loop(report):
    """Initiation interval and depth of the pipelined event loop, from the csynth XML of its Vitis HLS sub-function."""
    xml_path = next(Path(report).glob("anomaly_trigger_Pipeline_*_csynth.xml"))
    loop = ElementTree.parse(xml_path).getroot().find("PerformanceEstimates/SummaryOfLoopLatency")[0]
    return {"event_interval_cycles": int(loop.findtext("PipelineII")),
            "event_iteration_latency_cycles": int(loop.findtext("PipelineDepth"))}


def fits(row, max_pct):
    """Whether every resource estimate of the network stays under max_pct of the xc7z020."""
    return all(float(row[f"{resource}_pct"]) <= max_pct for resource in RESOURCES)


def main():
    args = parse_args()
    configure_tensorflow(42)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    with open(results_dir / "students.csv", encoding="utf-8") as handle:
        records = {row["student"]: row for row in csv.DictReader(handle)}
    names = args.students or list(records)
    _, _, info = load_scaler(Path(args.models_dir) / "pt_scaler.json")
    features = load_features(data_dir / BACKGROUND_FILE, info["n_events"])
    _, _, test_idx = split_indices(len(features), info["seed"])
    background = board_inputs(features[test_idx])
    del features
    signals = {name: board_inputs(load_features(data_dir / filename)) for name, (filename, _) in SIGNALS.items()}

    bitexact, tails, synthesis, thresholds = {}, [], {}, {}
    for name in names:
        model = load_encoder(Path(args.models_dir) / f"student_{name}.h5")
        output_dir = Path(args.output_root) / name
        start = time.time()
        hls_model, config = convert_student(model, output_dir, args.project)
        print(f"{name}: converted and compiled in {time.time() - start:.1f} s", flush=True)
        start = time.time()
        circuit = {"background": emulated(hls_model, student_inputs(background)),
                   **{signal: emulated(hls_model, student_inputs(x)) for signal, x in signals.items()}}
        seconds = time.time() - start
        exact = {"background": student_forward(model, student_inputs(background)),
                 **{signal: student_forward(model, student_inputs(x)) for signal, x in signals.items()}}
        qkeras = model.predict(student_inputs(background).astype(np.float32), batch_size=8192, verbose=0).reshape(-1)
        n_events = sum(len(values) for values in circuit.values())
        n_identical = sum(int(np.sum(circuit[key] == exact[key])) for key in circuit)
        bitexact[name] = {"n_events": n_events, "emulation_seconds": round(seconds, 1),
                          "hls_vs_float64_identical": n_identical,
                          "hls_vs_float64_fraction": n_identical / n_events,
                          "hls_vs_qkeras_float32_background_fraction": float(np.mean(qkeras == circuit["background"])),
                          "max_abs_diff_float64": float(max(np.abs(circuit[key] - exact[key]).max() for key in circuit)),
                          "lsb": 2.0 ** -13, "precisions": config["LayerName"]}
        print({key: value for key, value in bitexact[name].items() if key != "precisions"}, flush=True)
        scores = {key: student_score(values) for key, values in circuit.items()}
        thresholds[name] = thresholds_for(scores["background"])
        for signal in SIGNALS:
            row = {"student": name, "signal": signal}
            for key, fpr in FPRS.items():
                row[f"tpr_at_fpr_{key}_pct"] = round(100 * tpr_at_fpr(scores["background"], scores[signal], fpr)[0], 4)
            tails.append(row)
        group = args.vector_group
        top = np.argsort(scores["Ato4l"])[::-1][:group]
        vector_x = np.concatenate([background[:2 * group], signals["Ato4l"][top], signals["Ato4l"][:group]])
        vector_y = np.concatenate([circuit["background"][:2 * group], circuit["Ato4l"][top], circuit["Ato4l"][:group]])
        fired = write_student_vectors(output_dir / "vectors.txt", vector_x, vector_y, thresholds[name]["1e-5"]["register_code"])
        print(f"{name}: vectors {len(vector_x)} events, expected triggers {fired}", flush=True)
        if not args.skip_hls:
            network_xml = report_dir(args.hls_root, name, args.project) / f"{args.project}_csynth.xml"
            if not (args.reuse_hls and network_xml.exists()):
                run_hls("anomaly_student", f"student_{name}", "synth")
            synthesis[name] = csynth_summary(network_xml)
            print(f"{name}: {synthesis[name]}", flush=True)

    (results_dir / "bitexact.json").write_text(json.dumps(bitexact, indent=2) + "\n", encoding="utf-8")
    with open(results_dir / "tail.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tails[0].keys()))
        writer.writeheader()
        writer.writerows(tails)
    if args.skip_hls:
        return
    candidates = [name for name in names if fits(synthesis[name], args.max_pct)]
    chosen = max((float(records[name]["mean_ratio_to_teacher"]), name) for name in candidates)[1]
    print(f"chosen student: {chosen}", flush=True)
    (results_dir / "thresholds.json").write_text(json.dumps(thresholds[chosen], indent=2) + "\n", encoding="utf-8")
    trigger_dir = report_dir(args.hls_root, chosen, "anomaly_trigger")
    cosim_report = trigger_dir.parents[1] / "sim" / "report" / "anomaly_trigger_cosim.rpt"
    if not (args.reuse_hls and cosim_report.exists() and (results_dir / "anomaly_trigger_ip.zip").exists()):
        run_hls("anomaly_trigger", f"student_{chosen}", "csim", "synth", "cosim", "export")
    rows = []
    for name in names:
        row = {"student": name, "architecture": records[name]["architecture"], "fits": fits(synthesis[name], args.max_pct),
               "chosen": name == chosen, **synthesis[name]}
        rows.append(row)
    (results_dir / "reports").mkdir(parents=True, exist_ok=True)
    for name in names:
        source = report_dir(args.hls_root, name, args.project) / f"{args.project}_csynth.rpt"
        shutil.copy(source, results_dir / "reports" / f"student_{name}_network_csynth.rpt")
    shutil.copy(trigger_dir / "anomaly_trigger_csynth.rpt", results_dir / "reports" / f"student_{chosen}_trigger_csynth.rpt")
    shutil.copy(cosim_report, results_dir / "reports" / f"student_{chosen}_trigger_cosim.rpt")
    trigger = csynth_summary(trigger_dir / "anomaly_trigger_csynth.xml")
    loop = event_loop(trigger_dir)
    interval = loop["event_interval_cycles"]
    cosim = cosim_summary(cosim_report)
    n_vectors = 4 * args.vector_group
    first_event = cosim["cosim_latency_cycles"] - (n_vectors - 1) * interval
    trigger.update({**loop, "cosim_events": n_vectors, **cosim, "first_event_cycles": first_event})
    choice = {"chosen": chosen, "architecture": records[chosen]["architecture"], "max_pct": args.max_pct,
              "candidates": candidates, "rule": "highest mean TPR ratio to the teacher at FPR 1e-5 among the networks under max_pct",
              "mean_ratio_to_teacher": {name: float(records[name]["mean_ratio_to_teacher"]) for name in names},
              "trigger_ip": trigger}
    (results_dir / "choice.json").write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
    bitexact[chosen]["trigger_ip_csim_cosim"] = {"events": n_vectors, "expected": "hls4ml emulation words", **cosim}
    (results_dir / "bitexact.json").write_text(json.dumps(bitexact, indent=2) + "\n", encoding="utf-8")
    overlay = Path(args.overlay)
    overlay.mkdir(parents=True, exist_ok=True)
    design = {"design_point": f"student {chosen}, {records[chosen]['architecture']}, hls4ml io_parallel Latency RF 1, "
                              f"one event every {interval} cycles", "vivado_tag": args.vivado_tag, "fclk0_mhz": 100.0,
              "first_event_cycles": first_event, "interval_cycles": interval}
    (overlay / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    with open(results_dir / "synthesis.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
