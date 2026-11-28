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
                      DMA_BASE, DMA_ERRORS, DMA_IDLE, DMA_RESET, DMA_RUN, DMA_VLNV, FCLK0_MHZ, MM2S_DMACR, MM2S_DMASR,
                      MM2S_LENGTH, MM2S_SA, N_EVENTS, N_IN_WORDS, N_OUT_WORDS, N_TRIGGERED, S2MM_DMACR, S2MM_DMASR,
                      S2MM_DA, S2MM_LENGTH, THRESHOLD, TRIGGER_BASE, TRIGGER_VLNV, WORD_BYTES, compare_outputs,
                      count_triggers, find_ip, linear_fit, max_events, pl_estimate_us, tile_events, with_threshold)

HERE = Path(__file__).resolve().parent
TIMEOUT_S = 5.0
SWEEP = {"zero": 0, "max": 2 ** 32 - 1}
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
    """Load the overlay, set FCLK0, check the address map and allocate the DMA buffers."""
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
    info.update({"dma": f"{dma_name}@{dma_base:#x}", "trigger": f"{ip_name}@{ip_base:#x}"})
    if (dma_base, ip_base) != (DMA_BASE, TRIGGER_BASE):
        raise SystemExit(f"address map {dma_base:#x}, {ip_base:#x} differs from {DMA_BASE:#x}, {TRIGGER_BASE:#x}")
    afi = MMIO(AFI0_BASE, 0x100)
    info["afi0_before"] = [hex(afi.read(AFI_RDCHAN_CTRL)), hex(afi.read(AFI_WRCHAN_CTRL))]
    for offset in (AFI_RDCHAN_CTRL, AFI_WRCHAN_CTRL):
        afi.write(offset, afi.read(offset) & ~AFI_32BIT)
    info["afi0_after"] = [hex(afi.read(AFI_RDCHAN_CTRL)), hex(afi.read(AFI_WRCHAN_CTRL))]
    in_buf, cached_in = allocate_buffer(allocate, (largest, N_IN_WORDS))
    out_buf, cached_out = allocate_buffer(allocate, (largest, N_OUT_WORDS))
    info["buffers_cacheable"] = cached_in or cached_out
    hardware = {"dma": MMIO(DMA_BASE, 0x10000), "ip": MMIO(TRIGGER_BASE, 0x10000), "in_buf": in_buf, "out_buf": out_buf}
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


def run_batch(hardware, n_events, threshold):
    """One batch through the PL from Python: (wall-clock microseconds, n_triggered register)."""
    dma, ip = hardware["dma"], hardware["ip"]
    start = time.perf_counter()
    ip.write(N_EVENTS, n_events)
    ip.write(THRESHOLD, threshold)
    ip.write(AP_CTRL, AP_START)
    dma.write(S2MM_DMACR, DMA_RUN)
    dma.write(S2MM_DA, hardware["out_buf"].physical_address)
    dma.write(S2MM_LENGTH, n_events * N_OUT_WORDS * WORD_BYTES)
    dma.write(MM2S_DMACR, DMA_RUN)
    dma.write(MM2S_SA, hardware["in_buf"].physical_address)
    dma.write(MM2S_LENGTH, n_events * N_IN_WORDS * WORD_BYTES)
    while not dma.read(S2MM_DMASR) & DMA_IDLE or not ip.read(AP_CTRL) & AP_DONE_OR_IDLE:
        if (dma.read(S2MM_DMASR) | dma.read(MM2S_DMASR)) & DMA_ERRORS or time.perf_counter() - start > TIMEOUT_S:
            raise RuntimeError(f"batch of {n_events} failed: {status(hardware)}")
    elapsed = (time.perf_counter() - start) * 1e6
    return elapsed, int(ip.read(N_TRIGGERED))


def checked_run(hardware, n_events, threshold, expected):
    """Clear the output buffer, run one batch and compare it bit by bit."""
    out_buf = hardware["out_buf"]
    out_buf[:] = 0
    out_buf.flush()
    elapsed, n_triggered = run_batch(hardware, n_events, threshold)
    out_buf.invalidate()
    check = compare_outputs(out_buf[:n_events], expected[:n_events])
    check.update({"threshold": int(threshold), "n_triggered": n_triggered,
                  "expected_n_triggered": count_triggers(expected[:n_events])})
    check["ok"] = check["bit_exact"] and n_triggered == check["expected_n_triggered"]
    return elapsed, check


def timing_row(path, n_events, times_us, manifest, fclk_mhz):
    """One CSV row from the per-batch times of a path."""
    times_us = np.sort(np.asarray(times_us, dtype=float))
    median = float(np.median(times_us))
    hls = manifest["hls"]
    estimate = float(pl_estimate_us(n_events, hls["first_event_cycles"], hls["interval_cycles"], fclk_mhz))
    return {"path": path, "n_events": n_events, "reps": len(times_us), "median_us": round(median, 3),
            "min_us": round(float(times_us[0]), 3), "us_per_event": round(median / n_events, 4),
            "events_per_s": round(n_events / median * 1e6, 1) if median > 0 else None,
            "pl_estimate_us": round(estimate, 3)}


def python_timing(hardware, n_events, threshold, min_seconds):
    """Repeat a batch from Python until min_seconds have passed, at least three times."""
    times = []
    first = time.perf_counter()
    while time.perf_counter() - first < min_seconds or len(times) < 3:
        times.append(run_batch(hardware, n_events, threshold)[0])
    return times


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


def bench_binary(cxx, compile_here):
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
               "bench.cpp", "hls/anomaly_trigger.cpp", "firmware/anomaly_encoder.cpp", "-o", str(target)]
    print("compiling the C++ model of the IP (several minutes on the board)", flush=True)
    subprocess.run(command, cwd=HERE, check=True)
    return target, " ".join(command[:-2])


def run_bench(binary, *args):
    """Run bench from firmware/, where the hls4ml weights load from, and parse its check and timing lines."""
    result = subprocess.run([str(binary), *[str(arg) for arg in args]], cwd=HERE / "firmware", capture_output=True,
                            text=True)
    if result.returncode != 0:
        raise RuntimeError(f"bench {args[0]} failed: {result.stderr.strip()}")
    checks = [line.split(",") for line in result.stdout.splitlines() if line.startswith("check,")]
    timings = [line.split(",") for line in result.stdout.splitlines() if line.startswith("timing,")]
    return checks, timings


def pl_checks(hardware, manifest, arrays, sizes, threshold):
    """Bit-exact checks of every batch size and of a threshold sweep, driven from Python."""
    expected = tile_events(arrays["expected"], max(sizes))
    checks = []
    for n_events in sizes:
        checks.append({"path": "pl_python", "n_events": n_events, **checked_run(hardware, n_events, threshold, expected)[1]})
    n_sweep = min(len(arrays["expected"]), max(sizes))
    codes = {**{key: value["register_code"] for key, value in manifest["thresholds"].items()}, **SWEEP}
    for name, code in codes.items():
        swept = with_threshold(expected[:n_sweep], tile_events(arrays["scores"], n_sweep), code)
        checks.append({"path": f"pl_threshold_{name}", "n_events": n_sweep, **checked_run(hardware, n_sweep, code, swept)[1]})
    return checks


def pl_timing(hardware, manifest, binary, sizes, threshold, min_seconds, fclk_mhz, expected):
    """Timing rows from Python and from bench pl, and a check of the buffer bench pl left behind."""
    rows = [timing_row("pl_python", n, python_timing(hardware, n, threshold, min_seconds), manifest, fclk_mhz)
            for n in sizes]
    checks = []
    if binary is None:
        return rows, checks
    bench_checks, timings = run_bench(binary, "pl", hex(DMA_BASE), hex(TRIGGER_BASE),
                                      hex(hardware["in_buf"].physical_address),
                                      hex(hardware["out_buf"].physical_address), threshold,
                                      ",".join(str(n) for n in sizes), min_seconds)
    for _, _, n_events, reps, median, minimum in timings:
        row = timing_row("pl_c", int(n_events), [float(median)], manifest, fclk_mhz)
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
    return rows, checks


def arm_baseline(binary, manifest, arrays, sizes, threshold, min_seconds, fclk_mhz):
    """Bit-exact check and timing of the same C++ model on the ARM."""
    work = HERE / "build"
    largest = max(sizes)
    tile_events(arrays["inputs"], max(largest, len(arrays["inputs"]))).tofile(work / "inputs.bin")
    n_check = len(arrays["inputs"])
    bench_checks, _ = run_bench(binary, "run", work / "inputs.bin", n_check, threshold, work / "outputs.bin")
    got = np.fromfile(work / "outputs.bin", dtype=np.uint64)
    check = compare_outputs(got, arrays["expected"])
    n_triggered = int(bench_checks[0][3])
    check.update({"path": "arm", "threshold": threshold, "n_triggered": n_triggered,
                  "expected_n_triggered": count_triggers(arrays["expected"])})
    check["ok"] = check["bit_exact"] and n_triggered == check["expected_n_triggered"]
    _, timings = run_bench(binary, "arm", work / "inputs.bin", threshold, ",".join(str(n) for n in sizes), min_seconds)
    rows = []
    for _, _, n_events, reps, median, minimum in timings:
        row = timing_row("arm", int(n_events), [float(median)], manifest, fclk_mhz)
        row.update({"reps": int(reps), "min_us": float(minimum)})
        rows.append(row)
    return rows, [check]


def summarize(rows, checks, info):
    """Fit of the C-driven PL times, speedups and the overall verdict."""
    summary = {**info, "checks": checks, "all_ok": all(check["ok"] for check in checks)}
    pl = sorted((row["n_events"], row["median_us"]) for row in rows if row["path"] == "pl_c")
    if len(pl) >= 2:
        slope, intercept = linear_fit(*zip(*pl))
        summary["pl_fit"] = {"us_per_event": round(slope, 4), "overhead_us": round(intercept, 2)}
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
        print(f"{row['path']:>10} n={row['n_events']:>6} median {row['median_us']:>12.1f} us "
              f"{row['events_per_s'] or 0:>12.0f} events/s (PL estimate {row['pl_estimate_us']:.1f} us)")
    print({key: summary[key] for key in ("pl_fit", "arm_over_pl", "all_ok") if key in summary})


def main():
    args = parse_args()
    manifest, arrays = load_payload()
    sizes = [int(n) for n in (args.sizes or ",".join(str(n) for n in manifest["sizes"])).split(",")]
    arm_sizes = [int(n) for n in (args.arm_sizes or ",".join(str(n) for n in sizes)).split(",")]
    largest = max(sizes)
    if largest > max_events():
        raise SystemExit(f"{largest} events exceed the DMA length register ({max_events()})")
    threshold = int(manifest["threshold"]["register_code"])
    info = {"system": system_info(), "payload": {key: manifest[key] for key in ("n_events", "threshold", "created")},
            "dry_run": args.dry_run}
    binary, info["bench"] = bench_binary(args.cxx, args.compile)
    if args.dry_run:
        from mock_pynq import open_mock
        hardware, info["overlay"] = open_mock([binary], HERE / "build" / "mock", largest, HERE / "firmware",
                                              manifest["overlay"]["fclk0_mhz"])
    else:
        hardware, info["overlay"] = open_board(manifest, largest)
    fclk_mhz = float(info["overlay"]["fclk0_mhz"])
    hardware["in_buf"][:] = tile_events(arrays["inputs"], largest)
    hardware["in_buf"].flush()
    reset_dma(hardware)
    checks = pl_checks(hardware, manifest, arrays, sizes, threshold)
    expected = tile_events(arrays["expected"], largest)
    rows, more = pl_timing(hardware, manifest, None if args.dry_run else binary, sizes, threshold, args.min_seconds,
                           fclk_mhz, expected)
    checks += more
    if not args.skip_arm:
        arm_rows, arm_checks = arm_baseline(binary, manifest, arrays, arm_sizes, threshold, args.min_seconds, fclk_mhz)
        rows += arm_rows
        checks += arm_checks
    summary = summarize(rows, checks, info)
    write_results(HERE / args.results, rows, summary)
    print_summary(rows, summary)
    hardware["in_buf"].freebuffer()
    hardware["out_buf"].freebuffer()
    sys.exit(0 if summary["all_ok"] else 1)


if __name__ == "__main__":
    main()
