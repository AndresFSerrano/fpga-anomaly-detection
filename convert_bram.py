"""Stage 6 hardware: the chosen student fed from on-chip memory, one whole event per clock; HLS loops, cosim, overlay
description and, once Vivado has run, the implementation row."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree

from ad.hls import csynth_summary, report_integer
from convert_student import cosim_summary, run_hls

LOOPS = ["load", "run", "drain"]
MAX_EVENTS = 2048


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choice", default="results/stage5/choice.json")
    parser.add_argument("--network-synthesis", default="results/stage5/synthesis.csv")
    parser.add_argument("--hls-root", default="build/hls")
    parser.add_argument("--vectors-root", default="build/hls4ml_student")
    parser.add_argument("--results-dir", default="results/stage6")
    parser.add_argument("--overlay", default="overlay_student_bram")
    parser.add_argument("--vivado-tag", default="student_bram_100_probe")
    parser.add_argument("--reuse-hls", action="store_true")
    return parser.parse_args()


def read_rows(path):
    """Rows of a CSV file as dictionaries."""
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def loop_summary(report, loop):
    """II, iteration latency, trip count and latency range of one labelled pipelined loop and of its sub-function."""
    root = ElementTree.parse(Path(report) / f"anomaly_trigger_Pipeline_{loop}_csynth.xml").getroot()
    item = root.find(f"PerformanceEstimates/SummaryOfLoopLatency/{loop}")
    overall = root.find("PerformanceEstimates/SummaryOfOverallLatency")
    return {"ii_cycles": int(item.findtext("PipelineII")),
            "iteration_latency_cycles": int(item.findtext("PipelineDepth")),
            "trip_count": [report_integer(item.findtext("TripCount/range/min")),
                           report_integer(item.findtext("TripCount/range/max"))],
            "loop_latency_cycles": [report_integer(item.findtext("Latency/range/min")),
                                    report_integer(item.findtext("Latency/range/max"))],
            "call_latency_cycles": [report_integer(overall.findtext("Best-caseLatency")),
                                    report_integer(overall.findtext("Worst-caseLatency"))]}


def hierarchy_cells(path, instance):
    """LUTs, FFs, block RAMs and DSPs of one instance in a hierarchical utilization report."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] == instance:
            return {"ip_lut": int(cells[2]), "ip_ff": int(cells[6]), "ip_ramb36": int(cells[7]),
                    "ip_ramb18": int(cells[8]), "ip_dsp": int(cells[9])}
    raise KeyError(instance)


def implementation_row(results_dir, tag, hls):
    """Place-and-route row of the overlay with the trigger's cells next to the HLS estimate and loop schedule."""
    reports = results_dir / "reports"
    vivado = read_rows(reports / f"{tag}_summary.csv")[0]
    ip, loops = hls["trigger_ip"], hls["loops"]
    return {"point": vivado["point"], "fclk0_mhz": 100.0, "strategy": "default", "wns_ns": vivado["wns_ns"],
            "tns_ns": vivado["tns_ns"], "whs_ns": vivado["whs_ns"], "timing_met": float(vivado["wns_ns"]) >= 0,
            **{key: vivado[key] for key in ("lut", "lut_pct", "ff", "ff_pct", "dsp", "dsp_pct", "bram_tiles",
                                            "bram_pct")},
            **hierarchy_cells(reports / f"{tag}_utilization_hier.rpt", "trigger"),
            "hls_ip_lut": ip["LUT"], "hls_ip_ff": ip["FF"], "hls_ip_dsp": ip["DSP"], "hls_ip_bram18k": ip["BRAM_18K"],
            "hls_clock_ns": ip["estimated_clock_ns"], "student": hls["student"], "architecture": hls["architecture"],
            "network_latency_cycles": hls["network"]["latency_cycles"],
            **{f"{loop}_ii_cycles": loops[loop]["ii_cycles"] for loop in LOOPS},
            **{f"{loop}_iteration_latency_cycles": loops[loop]["iteration_latency_cycles"] for loop in LOOPS}}


def main():
    args = parse_args()
    choice = json.loads(Path(args.choice).read_text(encoding="utf-8"))
    student = choice["chosen"]
    network = next(row for row in read_rows(args.network_synthesis) if row["student"] == student)
    results_dir = Path(args.results_dir)
    (results_dir / "reports").mkdir(parents=True, exist_ok=True)
    tag = f"student_bram_{student}"
    solution = Path(args.hls_root) / tag / "anomaly_trigger_prj" / "solution1"
    report = solution / "syn" / "report"
    cosim_report = solution / "sim" / "report" / "anomaly_trigger_cosim.rpt"
    if not (args.reuse_hls and cosim_report.exists() and (results_dir / "anomaly_trigger_ip.zip").exists()):
        run_hls("anomaly_trigger", tag, "csim", "synth", "cosim", "export")
    loops = {loop: loop_summary(report, loop) for loop in LOOPS}
    if loops["run"]["ii_cycles"] != 1:
        raise SystemExit(f"run loop scheduled at II {loops['run']['ii_cycles']}, not 1")
    n_vectors = int((Path(args.vectors_root) / student / "vectors.txt").read_text(encoding="utf-8").split()[0])
    cosim = cosim_summary(cosim_report)
    per_event = sum(loops[loop]["ii_cycles"] for loop in LOOPS)
    first_event = cosim["cosim_latency_cycles"] - (n_vectors - 1) * per_event
    hls = {"student": student, "architecture": network["architecture"], "max_events": MAX_EVENTS,
           "network": {key: csynth_summary(report / "anomaly_student_csynth.xml")[key]
                       for key in ("latency_cycles", "interval_cycles")},
           "loops": loops, "trigger_ip": csynth_summary(report / "anomaly_trigger_csynth.xml"),
           "cosim_events": n_vectors, **cosim, "batch_cycles_per_event": per_event, "first_event_cycles": first_event}
    (results_dir / "hls.json").write_text(json.dumps(hls, indent=2) + "\n", encoding="utf-8")
    for name in ["anomaly_trigger", *[f"anomaly_trigger_Pipeline_{loop}" for loop in LOOPS]]:
        shutil.copy(report / f"{name}_csynth.rpt", results_dir / "reports" / f"{tag}_{name}_csynth.rpt")
    shutil.copy(cosim_report, results_dir / "reports" / f"{tag}_cosim.rpt")
    print(json.dumps({key: hls[key] for key in ("network", "loops", "cosim_latency_cycles", "first_event_cycles")}),
          flush=True)

    overlay = Path(args.overlay)
    overlay.mkdir(parents=True, exist_ok=True)
    run = loops["run"]
    design = {"design_point": f"student {student}, {network['architecture']}, hls4ml io_parallel Latency RF 1, up to "
                              f"{MAX_EVENTS} events loaded into on-chip memory, run loop at II {run['ii_cycles']}",
              "vivado_tag": args.vivado_tag, "fclk0_mhz": 100.0, "max_events": MAX_EVENTS,
              "first_event_cycles": first_event, "interval_cycles": per_event,
              "run_interval_cycles": run["ii_cycles"], "run_iteration_latency_cycles": run["iteration_latency_cycles"],
              "network_latency_cycles": hls["network"]["latency_cycles"],
              "network_interval_cycles": hls["network"]["interval_cycles"]}
    (overlay / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")

    if (results_dir / "reports" / f"{args.vivado_tag}_summary.csv").exists():
        row = implementation_row(results_dir, args.vivado_tag, hls)
        with open(results_dir / "implementation.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()
