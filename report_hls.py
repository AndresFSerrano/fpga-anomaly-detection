"""Collect Vitis HLS synthesis results of several design points into results/stage3."""
import argparse
import csv
import shutil
from pathlib import Path

from ad.hls import csynth_summary, loop_iteration_latency


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", nargs=2, action="append", metavar=("TAG", "DESCRIPTION"), required=True)
    parser.add_argument("--top", default="anomaly_trigger")
    parser.add_argument("--build-dir", default="build/hls")
    parser.add_argument("--results-dir", default="results/stage3")
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    (results_dir / "reports").mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, description in args.point:
        report_dir = Path(args.build_dir) / tag / f"{args.top}_prj" / "solution1" / "syn" / "report"
        if (report_dir / "anomaly_encoder_csynth.xml").exists():
            encoder = csynth_summary(report_dir / "anomaly_encoder_csynth.xml")
            latency, interval = encoder["latency_cycles"], encoder["interval_cycles"]
        else:
            latency = loop_iteration_latency(report_dir / "encode_events_csynth.xml")
            interval = latency
        row = {"point": tag, "description": description, "encoder_latency_cycles": latency,
               "encoder_latency_ns": 10.0 * latency, "encoder_interval_cycles": interval}
        row.update(csynth_summary(report_dir / f"{args.top}_csynth.xml"))
        rows.append(row)
        shutil.copy(report_dir / f"{args.top}_csynth.rpt", results_dir / "reports" / f"{tag}_csynth.rpt")
        print(rows[-1], flush=True)
    with open(results_dir / "synthesis.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
