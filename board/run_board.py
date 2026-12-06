"""Run the anomaly trigger on the PYNQ-Z1: bit-exact check against the hls4ml emulation, PL timing and the ARM baseline."""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ad.board import (AFI0_BASE, AFI_32BIT, AFI_RDCHAN_CTRL, AFI_WRCHAN_CTRL, AP_CTRL, AP_DONE_OR_IDLE, AP_START,
                      DMA_BASE, DMA_ERRORS, DMA_IDLE, DMA_RESET, DMA_RUN, DMA_VLNV, FABRIC_COLUMNS, FCLK0_MHZ,
                      GAP_COLUMNS, MM2S_DMACR, MM2S_DMASR, MM2S_LENGTH, MM2S_SA, N_EVENTS, N_IN_WORDS, N_OUT_WORDS,
                      N_TRIGGERED, PROBE_BASE, PROBE_CLEAR, PROBE_GAP_REVISION, PROBE_ID, PROBE_ID_VALUE,
                      PROBE_REGISTERS, PROBE_VLNV, S2MM_DMACR, S2MM_DMASR, S2MM_DA, S2MM_LENGTH, THRESHOLD,
                      TRIGGER_BASE, TRIGGER_VLNV, WORD_BYTES, compare_outputs, count_triggers, fabric_columns,
                      fabric_from_readings, find_ip, gap_fit, linear_fit, max_events, pl_estimate_us, tile_events,
                      with_threshold)

HERE = Path(__file__).resolve().parent
TIMEOUT_S = 5.0
SWEEP = {"zero": 0, "max": 2 ** 32 - 1}
HLS_GAP_KEYS = ["run_interval_cycles", "run_iteration_latency_cycles", "network_latency_cycles",
                "network_interval_cycles"]
ARM_FLAGS = ["-mcpu=cortex-a9", "-mfpu=neon", "-mfloat-abi=hard", "-Wno-psabi"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default=None)
    parser.add_argument("--arm-sizes", default=None)
    parser.add_argument("--min-seconds", type=float, default=2.0)
    parser.add_argument("--results", default="results")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--skip-arm", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256(path):
    """Hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_payload():
    """Manifest and arrays of the payload, after checking their hashes."""
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    arrays = {}
    for name, entry in manifest["files"].items():
        if sha256(HERE / entry["path"]) != entry["sha256"]:
            raise SystemExit(f"{entry['path']}: hash mismatch, copy the payload again")
        arrays[name] = np.load(HERE / entry["path"])
    return manifest, arrays


def shell(command):
    """Output of a shell command, or the error text."""
    try:
        return subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"error: {error}"


def system_info():
    """What the board says about itself."""
    return {"uname": " ".join(platform.uname()), "python": platform.python_version(), "numpy": np.__version__,
            "cpu": shell("grep -m1 -i 'model name' /proc/cpuinfo"),
            "cpu_khz": shell("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
            "start": time.strftime("%Y-%m-%d %H:%M:%S")}


def allocate_buffer(allocate, shape):
    """DMA buffer, uncached when this PYNQ version allows it."""
    try:
        return allocate(shape=shape, dtype=np.uint64, cacheable=False), False
    except TypeError:
        return allocate(shape=shape, dtype=np.uint64), True


def open_board(manifest, largest):
    """Load the overlay, set FCLK0, check the address map and the probe ID and allocate the DMA buffers."""
    import pynq
    from pynq import MMIO, Overlay, allocate
    from pynq.ps import Clocks

    overlay = Overlay(str(HERE / manifest["overlay"]["bit"]))
    wanted = float(manifest["overlay"].get("fclk0_mhz", FCLK0_MHZ))
    info = {"pynq": getattr(pynq, "__version__", "unknown"), "fclk0_mhz_after_load": Clocks.fclk0_mhz}
    Clocks.fclk0_mhz = wanted
    info["fclk0_mhz"] = Clocks.fclk0_mhz
    if abs(info["fclk0_mhz"] - wanted) > 0.5:
        raise SystemExit(f"FCLK0 is {info['fclk0_mhz']} MHz, expected {wanted}")
    (dma_name, dma_base), (ip_name, ip_base) = find_ip(overlay.ip_dict, DMA_VLNV), find_ip(overlay.ip_dict, TRIGGER_VLNV)
    try:
        probe_name, probe_base = find_ip(overlay.ip_dict, PROBE_VLNV)
    except LookupError:
        probe_name, probe_base = "probe (not in ip_dict, .hwh address)", PROBE_BASE
    info.update({"dma": f"{dma_name}@{dma_base:#x}", "trigger": f"{ip_name}@{ip_base:#x}",
                 "probe": f"{probe_name}@{probe_base:#x}"})
    if (dma_base, ip_base, probe_base) != (DMA_BASE, TRIGGER_BASE, PROBE_BASE):
        raise SystemExit(f"address map {dma_base:#x}, {ip_base:#x}, {probe_base:#x} differs from "
                         f"{DMA_BASE:#x}, {TRIGGER_BASE:#x}, {PROBE_BASE:#x}")
    probe = MMIO(PROBE_BASE, 0x10000)
    if probe.read(PROBE_ID) != PROBE_ID_VALUE:
        raise SystemExit(f"probe ID {probe.read(PROBE_ID):#x}, expected {PROBE_ID_VALUE:#x}")
    afi = MMIO(AFI0_BASE, 0x100)
    info["afi0_before"] = [hex(afi.read(AFI_RDCHAN_CTRL)), hex(afi.read(AFI_WRCHAN_CTRL))]
    for offset in (AFI_RDCHAN_CTRL, AFI_WRCHAN_CTRL):
        afi.write(offset, afi.read(offset) & ~AFI_32BIT)
    info["afi0_after"] = [hex(afi.read(AFI_RDCHAN_CTRL)), hex(afi.read(AFI_WRCHAN_CTRL))]
    in_buf, cached_in = allocate_buffer(allocate, (largest, N_IN_WORDS))
    out_buf, cached_out = allocate_buffer(allocate, (largest, N_OUT_WORDS))
    info["buffers_cacheable"] = cached_in or cached_out
    hardware = {"dma": MMIO(DMA_BASE, 0x10000), "ip": MMIO(TRIGGER_BASE, 0x10000), "probe": probe, "in_buf": in_buf,
                "out_buf": out_buf}
    return hardware, info


def status(hardware):
    """Status registers, for error messages."""
    dma, ip = hardware["dma"], hardware["ip"]
    return f"mm2s {dma.read(MM2S_DMASR):#x} s2mm {dma.read(S2MM_DMASR):#x} ctrl {ip.read(AP_CTRL):#x}"


def reset_dma(hardware):
    """Soft reset of both DMA channels, then set them running."""
    dma = hardware["dma"]
    dma.write(MM2S_DMACR, DMA_RESET)
    start = time.perf_counter()
    while dma.read(MM2S_DMACR) & DMA_RESET:
        if time.perf_counter() - start > TIMEOUT_S:
            raise RuntimeError(f"DMA reset stuck: {status(hardware)}")
    dma.write(MM2S_DMACR, DMA_RUN)
    dma.write(S2MM_DMACR, DMA_RUN)


def run_batch(hardware, n_events, threshold, first=0):
    """One batch through the PL from Python, from event first of the buffers: (wall-clock us, n_triggered register)."""
    dma, ip = hardware["dma"], hardware["ip"]
    start = time.perf_counter()
    ip.write(N_EVENTS, n_events)
    ip.write(THRESHOLD, threshold)
    ip.write(AP_CTRL, AP_START)
    dma.write(S2MM_DMACR, DMA_RUN)
    dma.write(S2MM_DA, hardware["out_buf"].physical_address + first * N_OUT_WORDS * WORD_BYTES)
    dma.write(S2MM_LENGTH, n_events * N_OUT_WORDS * WORD_BYTES)
    dma.write(MM2S_DMACR, DMA_RUN)
    dma.write(MM2S_SA, hardware["in_buf"].physical_address + first * N_IN_WORDS * WORD_BYTES)
    dma.write(MM2S_LENGTH, n_events * N_IN_WORDS * WORD_BYTES)
    while not dma.read(S2MM_DMASR) & DMA_IDLE or not ip.read(AP_CTRL) & AP_DONE_OR_IDLE:
        if (dma.read(S2MM_DMASR) | dma.read(MM2S_DMASR)) & DMA_ERRORS or time.perf_counter() - start > TIMEOUT_S:
            raise RuntimeError(f"batch of {n_events} failed: {status(hardware)}")
    elapsed = (time.perf_counter() - start) * 1e6
    return elapsed, int(ip.read(N_TRIGGERED))


def read_probe(hardware):
    """Probe registers after a batch."""
    return {name: int(hardware["probe"].read(offset)) for name, offset in PROBE_REGISTERS.items()}


def checked_run(hardware, n_events, threshold, expected, chunk=None):
    """Clear the output buffer, run the events in batches of at most chunk, each from its own place in the buffers,
    and compare them bit by bit; n_triggered adds up the register of every batch."""
    out_buf = hardware["out_buf"]
    out_buf[:] = 0
    out_buf.flush()
    chunk = chunk or max_events()
    runs = [run_batch(hardware, min(chunk, n_events - first), threshold, first) for first in range(0, n_events, chunk)]
    out_buf.invalidate()
    check = compare_outputs(out_buf[:n_events], expected[:n_events])
    check.update({"threshold": int(threshold), "batches": len(runs), "n_triggered": sum(n for _, n in runs),
                  "expected_n_triggered": count_triggers(expected[:n_events])})
    check["ok"] = check["bit_exact"] and check["n_triggered"] == check["expected_n_triggered"]
    return sum(elapsed for elapsed, _ in runs), check


def timing_row(path, n_events, times_us, manifest, fclk_mhz, fabric=None):
    """One CSV row from the per-batch times of a path, with the probe columns when there are any."""
    times_us = np.sort(np.asarray(times_us, dtype=float))
    median = float(np.median(times_us))
    hls = manifest["hls"]
    estimate = float(pl_estimate_us(n_events, hls["first_event_cycles"], hls["interval_cycles"], fclk_mhz))
    return {"path": path, "n_events": n_events, "reps": len(times_us), "median_us": round(median, 3),
            "min_us": round(float(times_us[0]), 3), "us_per_event": round(median / n_events, 4),
            "events_per_s": round(n_events / median * 1e6, 1) if median > 0 else None,
            "pl_estimate_us": round(estimate, 3), **(fabric or dict.fromkeys(FABRIC_COLUMNS + GAP_COLUMNS))}


def python_timing(hardware, n_events, threshold, min_seconds):
    """Repeat a batch from Python until min_seconds have passed, at least three times, clearing and reading the probe."""
    times, readings = [], []
    first = time.perf_counter()
    while time.perf_counter() - first < min_seconds or len(times) < 3:
        hardware["probe"].write(PROBE_CLEAR, 1)
        times.append(run_batch(hardware, n_events, threshold)[0])
        readings.append(read_probe(hardware))
    return times, readings


def prebuilt_bench():
    """The static binary cross-compiled on the PC, if it is there and runs on this machine."""
    prebuilt = HERE / "bin" / "bench_arm"
    if not prebuilt.exists():
        return None
    prebuilt.chmod(0o755)
    try:
        usable = subprocess.run([str(prebuilt)], capture_output=True).returncode == 1
    except OSError:
        usable = False
    return prebuilt if usable else None


def bench_binary(cxx, compile_here, project="anomaly_encoder"):
    """The C++ model of the IP: the cross-compiled binary, or bench.cpp compiled here with the hls4ml sources."""
    target = HERE / "build" / ("bench.exe" if os.name == "nt" else "bench")
    if target.exists():
        return target, "compiled here before"
    prebuilt = None if compile_here else prebuilt_bench()
    if prebuilt is not None:
        return prebuilt, "static binary from the Vitis arm-linux-gnueabihf-g++ 11.2, -O3 -mcpu=cortex-a9 -mfpu=neon"
    target.parent.mkdir(exist_ok=True)
    arch = ARM_FLAGS if platform.machine().startswith("arm") else []
    static = ["-static"] if os.name == "nt" else []
    command = [cxx, "-O3", "-std=c++14", *arch, *static, "-Ihls", "-Ifirmware", "-Ifirmware/ap_types", "-Iinclude",
               "bench.cpp", "hls/anomaly_trigger.cpp", f"firmware/{project}.cpp", "-o", str(target)]
    print("compiling the C++ model of the IP (several minutes on the board)", flush=True)
    subprocess.run(command, cwd=HERE, check=True)
    return target, " ".join(command[:-2])


def run_bench(binary, *args):
    """Run bench from firmware/, where the hls4ml weights load from, and parse its check, timing and fabric lines."""
    result = subprocess.run([str(binary), *[str(arg) for arg in args]], cwd=HERE / "firmware", capture_output=True,
                            text=True)
    if result.returncode != 0:
        raise RuntimeError(f"bench {args[0]} failed: {result.stderr.strip()}")
    lines = [line.split(",") for line in result.stdout.splitlines()]
    return tuple([line for line in lines if line[0] == kind] for kind in ("check", "timing", "fabric"))


def fabric_from_bench(line, fclk_mhz, gap=False):
    """Probe columns from a bench fabric line: size, repetitions, median cycles, interval range, beat check, and the
    median, range and last input beat of the cycles from the last input word to the first output word."""
    _, _, n_events, _, first, batch, interval_min, interval_max, beats_ok, *gap_values = line
    return fabric_columns(int(n_events), int(first), int(batch), int(interval_min), int(interval_max), beats_ok == "1",
                          fclk_mhz, [int(value) for value in gap_values] if gap else None)


def probe_has_gap(manifest):
    """Whether the overlay's probe counts the cycles from the last input word to the first output word."""
    return int(manifest.get("overlay", {}).get("probe_revision", 1)) >= PROBE_GAP_REVISION


def pl_checks(hardware, manifest, arrays, sizes, threshold, chunk=None):
    """Bit-exact checks of every batch size, then of the whole payload at each threshold of the sweep in batches of
    at most chunk events, driven from Python."""
    n_sweep = len(arrays["expected"])
    expected = tile_events(arrays["expected"], max(max(sizes), n_sweep))
    checks = []
    for n_events in sizes:
        checks.append({"path": "pl_python", "n_events": n_events,
                       **checked_run(hardware, n_events, threshold, expected, chunk)[1]})
    codes = {**{key: value["register_code"] for key, value in manifest["thresholds"].items()}, **SWEEP}
    for name, code in codes.items():
        swept = with_threshold(expected[:n_sweep], tile_events(arrays["scores"], n_sweep), code)
        checks.append({"path": f"pl_threshold_{name}", "n_events": n_sweep,
                       **checked_run(hardware, n_sweep, code, swept, chunk)[1]})
    return checks


def pl_timing(hardware, manifest, binary, sizes, threshold, min_seconds, fclk_mhz, expected):
    """Timing rows with probe cycles from Python and from bench pl, checks of the buffer bench pl left and of the beats."""
    rows, checks = [], []
    gap = probe_has_gap(manifest)
    for n in sizes:
        times, readings = python_timing(hardware, n, threshold, min_seconds)
        rows.append(timing_row("pl_python", n, times, manifest, fclk_mhz,
                               fabric_from_readings(readings, n, fclk_mhz, gap)))
    if binary is not None:
        bench_checks, timings, fabric = run_bench(binary, "pl", hex(DMA_BASE), hex(TRIGGER_BASE), hex(PROBE_BASE),
                                                  hex(hardware["in_buf"].physical_address),
                                                  hex(hardware["out_buf"].physical_address), threshold,
                                                  ",".join(str(n) for n in sizes), min_seconds)
        probe = {int(line[2]): fabric_from_bench(line, fclk_mhz, gap) for line in fabric}
        for _, _, n_events, reps, median, minimum in timings:
            row = timing_row("pl_c", int(n_events), [float(median)], manifest, fclk_mhz, probe.get(int(n_events)))
            row.update({"reps": int(reps), "min_us": float(minimum)})
            rows.append(row)
        for _, _, n_events, n_triggered, _ in bench_checks:
            n_events = int(n_events)
            wanted = count_triggers(expected[:n_events])
            checks.append({"path": "pl_c", "n_events": n_events, "n_triggered": int(n_triggered),
                           "expected_n_triggered": wanted, "ok": int(n_triggered) == wanted})
        hardware["out_buf"].invalidate()
        check = compare_outputs(hardware["out_buf"][:sizes[-1]], expected[:sizes[-1]])
        checks.append({"path": "pl_c_buffer", **check, "ok": check["bit_exact"]})
    checks.append({"path": "fabric_beats", "ok": all(row["fabric_beats_ok"] is True for row in rows)})
    return rows, checks


def model_outputs(binary, inputs, threshold, chunk, work):
    """Output words and n_triggered of the C++ model over every event, run in batches of at most chunk events."""
    outputs, n_triggered = [], 0
    for first in range(0, len(inputs), chunk):
        part = np.ascontiguousarray(inputs[first:first + chunk])
        part.tofile(work / "chunk.bin")
        bench_checks, _, _ = run_bench(binary, "run", work / "chunk.bin", len(part), threshold, work / "outputs.bin")
        outputs.append(np.fromfile(work / "outputs.bin", dtype=np.uint64))
        n_triggered += int(bench_checks[0][3])
    return np.concatenate(outputs), n_triggered


def arm_baseline(binary, manifest, arrays, sizes, threshold, min_seconds, fclk_mhz, chunk=None):
    """Bit-exact check, in batches of at most chunk events, and timing of the same C++ model on the ARM."""
    work = HERE / "build"
    work.mkdir(exist_ok=True)
    largest = max(sizes)
    chunk = chunk or max_events()
    got, n_triggered = model_outputs(binary, arrays["inputs"], threshold, chunk, work)
    check = compare_outputs(got, arrays["expected"])
    check.update({"path": "arm", "threshold": threshold, "batches": -(-len(arrays["inputs"]) // chunk),
                  "n_triggered": n_triggered, "expected_n_triggered": count_triggers(arrays["expected"])})
    check["ok"] = check["bit_exact"] and n_triggered == check["expected_n_triggered"]
    tile_events(arrays["inputs"], max(largest, len(arrays["inputs"]))).tofile(work / "inputs.bin")
    _, timings, _ = run_bench(binary, "arm", work / "inputs.bin", threshold, ",".join(str(n) for n in sizes),
                              min_seconds)
    rows = []
    for _, _, n_events, reps, median, minimum in timings:
        row = timing_row("arm", int(n_events), [float(median)], manifest, fclk_mhz)
        row.update({"reps": int(reps), "min_us": float(minimum)})
        rows.append(row)
    return rows, [check]


def fabric_summary(rows, hls, fclk_mhz):
    """Probe cycles of the bench pl rows, or of the Python ones without bench: first event, batches, their fit and HLS."""
    measured = [row for row in rows if row["fabric_batch_cycles"] is not None]
    if not measured:
        return None
    source = "pl_c" if any(row["path"] == "pl_c" for row in measured) else "pl_python"
    chosen = [row for row in measured if row["path"] == source]
    n_events, first, batch = zip(*sorted((row["n_events"], row["fabric_first_cycles"], row["fabric_batch_cycles"])
                                         for row in chosen))
    lows = [row["fabric_interval_min"] for row in chosen if row["fabric_interval_min"] is not None]
    highs = [row["fabric_interval_max"] for row in chosen if row["fabric_interval_max"] is not None]
    summary = {"source": source, "fclk0_mhz": fclk_mhz, "first_event_cycles": first[0],
               "first_event_us": round(first[0] / fclk_mhz, 3), "first_event_cycles_range": [min(first), max(first)],
               "batch_cycles": dict(zip(n_events, batch)),
               "interval_cycles_range": [min(lows), max(highs)] if lows else None,
               "beats_ok": all(row["fabric_beats_ok"] for row in measured),
               "hls_first_event_cycles": hls["first_event_cycles"], "hls_interval_cycles": hls["interval_cycles"]}
    if len(n_events) >= 2:
        slope, intercept = linear_fit(n_events, batch)
        summary.update({"cycles_per_event": round(slope, 2), "offset_cycles": round(intercept, 1),
                        "us_per_event": round(slope / fclk_mhz, 4)})
    return summary


def gap_summary(rows, hls, fclk_mhz):
    """Probe cycles from the last input word to the first output word per batch size, from bench pl or else Python,
    and their least-squares fit c + L + (N - 1) II, with the event rate that II gives at the clock."""
    measured = [row for row in rows if row["fabric_gap_cycles"] is not None]
    if not measured:
        return None
    source = "pl_c" if any(row["path"] == "pl_c" for row in measured) else "pl_python"
    n_events, gap, low, high, last_in = zip(*sorted(
        (row["n_events"], row["fabric_gap_cycles"], row["fabric_gap_min"], row["fabric_gap_max"],
         row["fabric_last_in_cycles"]) for row in measured if row["path"] == source))
    summary = {"source": source, "fclk0_mhz": fclk_mhz, "gap_cycles": dict(zip(n_events, gap)),
               "gap_cycles_range": {n: [lowest, highest] for n, lowest, highest in zip(n_events, low, high)},
               "last_in_cycles": dict(zip(n_events, last_in)),
               "hls": {key: hls[key] for key in HLS_GAP_KEYS if key in hls}}
    if len(n_events) >= 2:
        interval, latency = gap_fit(n_events, gap)
        residuals = np.asarray(gap, dtype=float) - latency - (np.asarray(n_events, dtype=float) - 1) * interval
        summary.update({"ii_cycles": round(interval, 4), "c_plus_l_cycles": round(latency, 2),
                        "c_plus_l_us": round(latency / fclk_mhz, 4),
                        "max_residual_cycles": round(float(np.abs(residuals).max()), 2),
                        "events_per_s_at_ii": round(fclk_mhz * 1e6 / interval)})
    return summary


def summarize(rows, checks, info, hls):
    """Fit of the C-driven PL times, the fabric probe section, speedups and the overall verdict."""
    summary = {**info, "checks": checks, "all_ok": all(check["ok"] for check in checks)}
    pl = sorted((row["n_events"], row["median_us"]) for row in rows if row["path"] == "pl_c")
    if len(pl) >= 2:
        slope, intercept = linear_fit(*zip(*pl))
        summary["pl_fit"] = {"us_per_event": round(slope, 4), "overhead_us": round(intercept, 2)}
    fabric = fabric_summary(rows, hls, float(info["overlay"]["fclk0_mhz"]))
    if fabric is not None:
        summary["fabric"] = fabric
    gap = gap_summary(rows, hls, float(info["overlay"]["fclk0_mhz"]))
    if gap is not None:
        summary["gap"] = gap
    by_size = {}
    for row in rows:
        by_size.setdefault(row["n_events"], {})[row["path"]] = row["median_us"]
    summary["arm_over_pl"] = {}
    for n_events, paths in sorted(by_size.items()):
        pl = paths.get("pl_c", paths.get("pl_python"))
        if "arm" in paths and pl:
            summary["arm_over_pl"][n_events] = round(paths["arm"] / pl, 2)
    summary["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return summary


def write_results(results, rows, summary):
    """timing.csv and summary.json in the results folder."""
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "timing.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def print_summary(rows, summary):
    """A few lines for the console."""
    for check in summary["checks"]:
        flag = "ok" if check["ok"] else "FAILED"
        exact = f"{check.get('events_bit_exact', '-')}/{check.get('n_events', '-')} bit-exact"
        print(f"{check['path']:>20} n={check.get('n_events', '-'):>6} {exact}, n_triggered "
              f"{check.get('n_triggered')} (expected {check.get('expected_n_triggered')}) {flag}")
    for row in rows:
        fabric = "" if row["fabric_batch_us"] is None else f", fabric {row['fabric_batch_us']:.1f} us"
        print(f"{row['path']:>10} n={row['n_events']:>6} median {row['median_us']:>12.1f} us "
              f"{row['events_per_s'] or 0:>12.0f} events/s (PL estimate {row['pl_estimate_us']:.1f} us{fabric})")
    print({key: summary[key] for key in ("pl_fit", "fabric", "gap", "arm_over_pl", "all_ok") if key in summary})


def main():
    args = parse_args()
    manifest, arrays = load_payload()
    sizes = [int(n) for n in (args.sizes or ",".join(str(n) for n in manifest["sizes"])).split(",")]
    arm_sizes = [int(n) for n in (args.arm_sizes or ",".join(str(n) for n in sizes)).split(",")]
    largest = max(sizes)
    chunk = min(max_events(), int(manifest.get("max_events") or max_events()))
    if max(largest, *arm_sizes) > chunk:
        raise SystemExit(f"{max(largest, *arm_sizes)} events exceed the largest batch of this design ({chunk}), set by "
                         f"the DMA length register or the IP's on-chip memory")
    n_buffer = max(largest, len(arrays["inputs"]))
    threshold = int(manifest["threshold"]["register_code"])
    info = {"system": system_info(), "payload": {key: manifest[key] for key in ("n_events", "threshold", "created")},
            "dry_run": args.dry_run, "batch_limit": chunk}
    binary, info["bench"] = bench_binary(args.cxx, args.compile, manifest.get("project", "anomaly_encoder"))
    if args.dry_run:
        from mock_pynq import open_mock
        hardware, info["overlay"] = open_mock([binary], HERE / "build" / "mock", n_buffer, HERE / "firmware",
                                              manifest["overlay"]["fclk0_mhz"])
    else:
        hardware, info["overlay"] = open_board(manifest, n_buffer)
    fclk_mhz = float(info["overlay"]["fclk0_mhz"])
    hardware["in_buf"][:] = tile_events(arrays["inputs"], n_buffer)
    hardware["in_buf"].flush()
    reset_dma(hardware)
    checks = pl_checks(hardware, manifest, arrays, sizes, threshold, chunk)
    expected = tile_events(arrays["expected"], largest)
    rows, more = pl_timing(hardware, manifest, None if args.dry_run else binary, sizes, threshold, args.min_seconds,
                           fclk_mhz, expected)
    checks += more
    if not args.skip_arm:
        arm_rows, arm_checks = arm_baseline(binary, manifest, arrays, arm_sizes, threshold, args.min_seconds, fclk_mhz,
                                            chunk)
        rows += arm_rows
        checks += arm_checks
    summary = summarize(rows, checks, info, manifest["hls"])
    write_results(HERE / args.results, rows, summary)
    print_summary(rows, summary)
    hardware["in_buf"].freebuffer()
    hardware["out_buf"].freebuffer()
    sys.exit(0 if summary["all_ok"] else 1)


if __name__ == "__main__":
    main()
