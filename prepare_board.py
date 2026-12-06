"""Pack what the PYNQ-Z1 needs: test events as AXI words, expected outputs from the hls4ml emulation, overlay and sources."""
import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import h5py
import numpy as np

from ad.board import (DMA_BASE, PROBE_BASE, TRIGGER_BASE, compare_outputs, count_triggers, hwh_address_map,
                      hwh_parameters, score_codes, unpack_inputs, with_threshold)
from ad.data import BACKGROUND_FILE, N_FEATURES, N_OBJECTS, SIGNALS, clean_features, hardware_inputs, load_scaler, split_indices
from ad.hls import INPUT_TYPE, MINGW_BIN, output_words, pack_words, poly_score, quantize_fixed, to_raw
from ad.student import student_inputs, student_output_words, student_score

ROOT = Path(__file__).resolve().parent
VITIS_HLS_INCLUDE = Path("Z:/Xilinx/Vitis_HLS/2022.2/include")
ARM_CXX = Path("Z:/Xilinx/Vitis/2022.2/gnu/aarch32/nt/gcc-arm-linux-gnueabi/bin/arm-linux-gnueabihf-g++.exe")
ARM_SYSROOT = ARM_CXX.parents[1] / "cortexa9t2hf-neon-xilinx-linux-gnueabi"
SIZES = [1, 16, 256, 4096, 65536]
BRAM_SIZES = [1, 2, 4, 16, 256, 2048]
TEXT_SUFFIXES = {".py", ".sh", ".cpp", ".h", ".txt", ".json"}
KIT_FILES = {"run_board.py": "board/run_board.py", "run_board.sh": "board/run_board.sh",
             "mock_pynq.py": "board/mock_pynq.py", "bench.cpp": "board/bench.cpp", "ad/board.py": "ad/board.py"}
WRAPPER = ["anomaly_trigger.h", "anomaly_trigger.cpp"]
FIRMWARE = ["defines.h", "parameters.h", "weights", "nnet_utils", "ap_types"]
DESIGNS = {
    "teacher": {"encoder_dir": "build/hls4ml_encoder", "project": "anomaly_encoder", "vectors": "build/hls/vectors.txt",
                "thresholds": "results/stage3/thresholds.json", "overlay": "overlay", "out": "build/board_payload",
                "wrapper": "hls", "folder": "anomaly-z1", "network": "teacher", "sizes": SIZES, "max_events": None},
    "student": {"encoder_dir": "build/hls4ml_student/{student}", "project": "anomaly_student",
                "vectors": "build/hls4ml_student/{student}/vectors.txt", "thresholds": "results/stage5/thresholds.json",
                "overlay": "overlay_student", "out": "build/board_payload_student", "wrapper": "hls/student",
                "folder": "anomaly-z1-student", "network": "student", "sizes": SIZES, "max_events": None},
    "student_bram": {"encoder_dir": "build/hls4ml_student/{student}", "project": "anomaly_student",
                     "vectors": "build/hls4ml_student/{student}/vectors.txt",
                     "thresholds": "results/stage5/thresholds.json", "overlay": "overlay_student_bram",
                     "out": "build/board_payload_student_bram", "wrapper": "hls/student_bram",
                     "folder": "anomaly-z1-student-bram", "network": "student", "sizes": BRAM_SIZES,
                     "max_events": 2048},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", nargs="?", choices=list(DESIGNS), default="teacher")
    parser.add_argument("--student", default=None)
    parser.add_argument("--choice", default="results/stage5/choice.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--encoder-dir", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--vectors", default=None)
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--fpr", default="1e-5")
    parser.add_argument("--overlay", default=None)
    parser.add_argument("--n-background", type=int, default=15360)
    parser.add_argument("--n-signal", type=int, default=1024)
    parser.add_argument("--signal", default="Ato4l")
    parser.add_argument("--signal-pool", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--no-cross", action="store_true")
    parser.add_argument("--out", default=None)
    return design_defaults(parser.parse_args())


def design_defaults(args):
    """Fill the settings left out on the command line with those of the design; the student is the one stage 5 chose."""
    if DESIGNS[args.design]["network"] == "student" and args.student is None:
        args.student = json.loads(Path(args.choice).read_text(encoding="utf-8"))["chosen"]
    for key, value in DESIGNS[args.design].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value.format(student=args.student) if isinstance(value, str) else value)
    return args


def load_emulation(encoder_dir, project, n_arrays=3):
    """The double-precision entry point of an hls4ml emulation library: input array, then one array per output."""
    stamp = re.search(r"LIB_STAMP=(\w+)", (encoder_dir / "build_lib.sh").read_text(encoding="utf-8")).group(1)
    os.add_dll_directory(str(MINGW_BIN))
    library = ctypes.CDLL(str(encoder_dir / "firmware" / f"{project}-{stamp}.so"))
    function = getattr(library, f"{project}_double")
    row = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    function.argtypes = [row] * n_arrays
    function.restype = None
    return function, stamp


def emulate(function, x):
    """(mu, log_var) of each event from the emulation library."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    mu, log_var = np.zeros((len(x), 3)), np.zeros((len(x), 3))
    for index in range(len(x)):
        function(x[index], mu[index], log_var[index])
    return mu, log_var


def emulate_student(function, x):
    """Student network output of each event from its emulation library, for board inputs x."""
    x = np.ascontiguousarray(student_inputs(x), dtype=np.float64)
    y = np.zeros((len(x), 1))
    for index in range(len(x)):
        function(x[index], y[index])
    return y[:, 0]


def expected_outputs(network, function, x, threshold_code):
    """Output words, exact score codes (2^-32) and trigger bits that the network's emulation gives for board inputs x."""
    if network == "student":
        y = emulate_student(function, x)
        first, second, fire = student_output_words(y, threshold_code)
        return np.column_stack([first, second]), score_codes(student_score(y)), fire
    mu, log_var = emulate(function, x)
    first, second, fire = output_words(mu, log_var, threshold_code)
    return np.column_stack([first, second]), score_codes(poly_score(mu, log_var)), fire


def check_vectors(network, function, path):
    """Rerun the testbench vectors that passed C/RTL cosimulation and compare the words."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    n_events, threshold_code = (int(value) for value in lines[0].split())
    rows = np.array([[int(token, 16) for token in line.split()] for line in lines[1:n_events + 1]], dtype=np.uint64)
    expected, _, _ = expected_outputs(network, function, unpack_inputs(rows[:, :15]), threshold_code)
    return compare_outputs(expected, rows[:, 15:])


def load_rows(path, indices, chunk_size=500000):
    """(len(indices), 19, 3) features of the given rows, read chunk by chunk to keep memory low."""
    order = np.argsort(indices)
    wanted = np.asarray(indices)[order]
    features = np.empty((len(wanted), N_OBJECTS, N_FEATURES), dtype=np.float32)
    with h5py.File(path, "r") as handle:
        dataset = handle["Particles"]
        for start in range(0, int(wanted[-1]) + 1, chunk_size):
            low, high = np.searchsorted(wanted, [start, start + chunk_size])
            if low < high:
                block = clean_features(dataset[start:min(start + chunk_size, int(wanted[-1]) + 1)])
                features[order[low:high]] = block[wanted[low:high] - start]
    return features


def select_events(args, function, threshold_score, rng):
    """Random test-split background, random signal and the signal events closest to the threshold."""
    data_dir = Path(args.data_dir)
    _, _, info = load_scaler(Path(args.models_dir) / "pt_scaler.json")
    _, _, test_idx = split_indices(info["n_events"], info["seed"])
    rows = rng.choice(test_idx, size=args.n_background, replace=False)
    background = quantize_fixed(hardware_inputs(load_rows(data_dir / BACKGROUND_FILE, rows)), *INPUT_TYPE)
    pool_rows = np.arange(args.signal_pool)
    pool = quantize_fixed(hardware_inputs(load_rows(data_dir / SIGNALS[args.signal][0], pool_rows)), *INPUT_TYPE)
    pool_score = expected_outputs(args.network, function, pool, 0)[1] / 2.0 ** 32
    n_random = args.n_signal // 2
    random_part = rng.choice(len(pool), size=n_random, replace=False)
    taken = set(random_part.tolist())
    closest = [index for index in np.argsort(np.abs(pool_score - threshold_score)) if index not in taken]
    edge_part = np.array(closest[:args.n_signal - n_random])
    x = np.concatenate([background, pool[random_part], pool[edge_part]])
    labels = np.concatenate([np.zeros(len(background)), np.ones(n_random), np.full(len(edge_part), 2)]).astype(np.uint8)
    order = rng.permutation(len(x))
    return x[order], labels[order]


def copy_text_or_binary(source, target):
    """Copy a file; text sources get LF line endings for the board."""
    target.parent.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    if source.suffix in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    target.write_bytes(data)


def copy_kit(out, overlay, encoder_dir, project, wrapper):
    """Board program, the design's IP sources and hls4ml firmware, the AXIS header and the overlay."""
    for name, source in KIT_FILES.items():
        copy_text_or_binary(ROOT / source, out / name)
    for name in WRAPPER:
        copy_text_or_binary(ROOT / wrapper / name, out / "hls" / name)
    copy_text_or_binary(VITIS_HLS_INCLUDE / "ap_axi_sdata.h", out / "include" / "ap_axi_sdata.h")
    for name in [f"{project}.cpp", f"{project}.h", *FIRMWARE]:
        source = encoder_dir / "firmware" / name
        files = [source] if source.is_file() else sorted(path for path in source.rglob("*") if path.is_file())
        for path in files:
            copy_text_or_binary(path, out / "firmware" / path.relative_to(encoder_dir / "firmware"))
    for name in ["anomaly_trigger.bit", "anomaly_trigger.hwh", "design.json"]:
        copy_text_or_binary(overlay / name, out / "overlay" / name)


def cross_compile(out, project):
    """Static ARM build of bench.cpp with the same g++ 11.2 the board has; it loads the weights from firmware/."""
    target = (out / "bin" / "bench_arm").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [str(ARM_CXX), f"--sysroot={ARM_SYSROOT}", "-O3", "-std=c++14", "-mcpu=cortex-a9", "-mfpu=neon",
               "-mfloat-abi=hard", "-Wno-psabi", "-static", "-Ihls", "-Ifirmware", "-Ifirmware/ap_types", "-Iinclude",
               "bench.cpp", "hls/anomaly_trigger.cpp", f"firmware/{project}.cpp", "-o", str(target)]
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(command, cwd=out, check=True, creationflags=flags)
    return " ".join(command[:-2])


def file_entry(path, out):
    """Path, shape and hash of a saved array."""
    array = np.load(path)
    return {"path": path.relative_to(out).as_posix(), "shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def overlay_entry(overlay):
    """Address map, clock and probe revision of the overlay, read from its .hwh."""
    hwh = overlay / "anomaly_trigger.hwh"
    addresses = {name: {"base": hex(base), "high": hex(high), "vlnv": vlnv}
                 for name, (base, high, vlnv) in hwh_address_map(hwh).items()}
    ps = hwh_parameters(hwh, "ps7")
    entry = {"bit": "overlay/anomaly_trigger.bit", "hwh": "overlay/anomaly_trigger.hwh", "addresses": addresses,
             "fclk0_mhz": float(ps["PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ"]),
             "fclk0_divisors": [int(ps["PCW_FCLK0_PERIPHERAL_DIVISOR0"]), int(ps["PCW_FCLK0_PERIPHERAL_DIVISOR1"])],
             "bit_bytes": (overlay / "anomaly_trigger.bit").stat().st_size,
             "probe_revision": int(hwh_parameters(hwh, "probe").get("REVISION", 1))}
    bases = {item["vlnv"].rsplit(":", 1)[0]: int(item["base"], 16) for item in addresses.values()}
    if (bases.get("xilinx.com:ip:axi_dma") != DMA_BASE or bases.get("user:hls:anomaly_trigger") != TRIGGER_BASE
            or bases.get("xilinx.com:module_ref:axis_probe") != PROBE_BASE):
        raise SystemExit(f"unexpected address map in {hwh}: {addresses}")
    return entry


def git_commit():
    """Commit of the working tree, for the manifest."""
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def folder_bytes(path):
    """Total size of the files under a folder."""
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main():
    args = parse_args()
    out, overlay, encoder_dir = Path(args.out), Path(args.overlay), Path(args.encoder_dir)
    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    threshold = thresholds[args.fpr]
    function, stamp = load_emulation(encoder_dir, args.project, 2 if args.network == "student" else 3)
    vectors = check_vectors(args.network, function, args.vectors)
    print(f"emulation {stamp} against the cosim vectors: {vectors}", flush=True)
    if not vectors["bit_exact"]:
        raise SystemExit("the emulation library does not reproduce the cosimulated vectors")
    rng = np.random.default_rng(args.seed)
    x, labels = select_events(args, function, threshold["score"], rng)
    expected, scores, fire = expected_outputs(args.network, function, x, threshold["register_code"])
    if not np.array_equal(with_threshold(expected, scores, threshold["register_code"]), expected):
        raise SystemExit("trigger bits from the exact scores disagree with the expected words")

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    arrays = {"inputs": pack_words(to_raw(x, *INPUT_TYPE)), "expected": expected, "scores": scores, "labels": labels}
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array)
    copy_kit(out, overlay, encoder_dir, args.project, args.wrapper)
    cross = None if args.no_cross or not ARM_CXX.exists() else cross_compile(out, args.project)
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(), "design": args.design,
                "student": args.student, "project": args.project, "n_events": len(x),
                "n_background": int((labels == 0).sum()), "n_signal_random": int((labels == 1).sum()),
                "n_signal_near_threshold": int((labels == 2).sum()), "signal": args.signal, "seed": args.seed,
                "threshold": {"fpr": args.fpr, **threshold}, "thresholds": thresholds,
                "expected_n_triggered": count_triggers(expected),
                "expected_n_triggered_by_label": {str(label): int(fire[labels == label].sum()) for label in range(3)},
                "files": {name: file_entry(out / f"{name}.npy", out) for name in arrays},
                "overlay": overlay_entry(overlay), "sizes": args.sizes, "max_events": args.max_events,
                "hls": json.loads((overlay / "design.json").read_text(encoding="utf-8")),
                "emulation": {"library": f"{args.project}-{stamp}.so", "cosim_vectors": vectors},
                "arm_prebuilt": cross}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    archive = out.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(item for item in out.rglob("*") if item.is_file()):
            info = tar.gettarinfo(str(path), arcname=f"{args.folder}/{path.relative_to(out).as_posix()}")
            info.mode = 0o755 if path.suffix == ".sh" or path.name == "bench_arm" else 0o644
            info.uid = info.gid = 1000
            info.uname = info.gname = "xilinx"
            with open(path, "rb") as handle:
                tar.addfile(info, handle)
    print(f"{len(x)} events, {manifest['expected_n_triggered']} expected triggers "
          f"{manifest['expected_n_triggered_by_label']}, threshold code {threshold['register_code']}")
    print(f"{out}: {folder_bytes(out) / 1e6:.2f} MB, {archive}: {archive.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
