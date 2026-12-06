"""Software stand-in for the overlay in a dry run: DMA, IP and probe register files whose batches run on the C++ model."""
import subprocess
from pathlib import Path

import numpy as np

from ad.board import (AP_CTRL, AP_START, DMA_IDLE, DMA_RESET, FCLK0_MHZ, MM2S_DMACR, MM2S_DMASR, MM2S_LENGTH,
                      MM2S_SA, N_EVENTS, N_IN_WORDS, N_OUT_WORDS, N_TRIGGERED, PROBE_CLEAR, PROBE_DONE, PROBE_ID,
                      PROBE_ID_VALUE, PROBE_REGISTERS, S2MM_DA, S2MM_DMASR, S2MM_LENGTH, THRESHOLD, WORD_BYTES)

IN_PHYS = 0x16000000
OUT_PHYS = 0x1E000000
AP_IDLE = 0x4
AP_DONE = 0x2
FIRST_CYCLES = 202
INTERVAL_CYCLES = 179
GAP_CYCLES = 16
GAP_INTERVAL_CYCLES = 1


class Buffer(np.ndarray):
    """numpy array with the methods and physical address of a PYNQ buffer."""

    def flush(self):
        """Nothing to flush in host memory."""

    def invalidate(self):
        """Nothing to invalidate in host memory."""

    def freebuffer(self):
        """Nothing to free."""


class Registers:
    """32-bit register file that tells its owner about every write."""

    def __init__(self, on_write, on_read=None):
        self.values = {}
        self.on_write = on_write
        self.on_read = on_read

    def read(self, offset):
        value = self.values.get(offset, 0)
        if self.on_read is not None:
            self.on_read(offset)
        return value

    def write(self, offset, value):
        self.values[offset] = int(value) & 0xFFFFFFFF
        self.on_write(offset)


class MockTrigger:
    """DMA, anomaly trigger and probe: a batch runs once ap_start and both transfer lengths have been written."""

    def __init__(self, command, work, largest, cwd=None):
        self.command, self.work, self.cwd = [str(part) for part in command], Path(work), cwd
        self.work.mkdir(parents=True, exist_ok=True)
        self.in_buf = self.buffer((largest, N_IN_WORDS), IN_PHYS)
        self.out_buf = self.buffer((largest, N_OUT_WORDS), OUT_PHYS)
        self.dma = Registers(self.dma_write)
        self.ip = Registers(self.ip_write, self.ip_read)
        self.ip.values[AP_CTRL] = AP_IDLE
        self.probe = Registers(self.probe_write)
        self.probe_write(PROBE_CLEAR)
        self.probe.values[PROBE_ID] = PROBE_ID_VALUE
        self.armed = set()
        self.batches = 0
        self.batch_sizes = []

    @staticmethod
    def buffer(shape, physical_address):
        array = np.zeros(shape, dtype=np.uint64).view(Buffer)
        array.physical_address = physical_address
        return array

    def dma_write(self, offset):
        if offset == MM2S_DMACR and self.dma.values[offset] & DMA_RESET:
            self.dma.values.update({MM2S_DMACR: 0, MM2S_DMASR: DMA_IDLE, S2MM_DMASR: DMA_IDLE})
            self.armed.clear()
        if offset in (MM2S_LENGTH, S2MM_LENGTH):
            status = MM2S_DMASR if offset == MM2S_LENGTH else S2MM_DMASR
            self.dma.values[status] = 0
            self.armed.add(offset)
            self.maybe_run()

    def ip_write(self, offset):
        if offset == AP_CTRL and self.ip.values[offset] & AP_START:
            self.ip.values[AP_CTRL] = AP_START
            self.armed.add(AP_CTRL)
            self.maybe_run()

    def ip_read(self, offset):
        if offset == AP_CTRL:
            self.ip.values[AP_CTRL] &= ~AP_DONE

    def probe_write(self, offset):
        if offset == PROBE_CLEAR:
            self.probe.values.update(dict.fromkeys(PROBE_REGISTERS.values(), 0))
            self.probe.values[PROBE_REGISTERS["min_interval"]] = 2 ** 32 - 1

    def probe_batch(self, n_events):
        single = n_events < 2
        values = {"status": PROBE_DONE, "first_out": FIRST_CYCLES,
                  "last_out": FIRST_CYCLES + (n_events - 1) * INTERVAL_CYCLES + N_OUT_WORDS - 1,
                  "in_beats": n_events * N_IN_WORDS, "out_beats": n_events * N_OUT_WORDS,
                  "min_interval": 2 ** 32 - 1 if single else INTERVAL_CYCLES,
                  "max_interval": 0 if single else INTERVAL_CYCLES,
                  "gap": GAP_CYCLES + (n_events - 1) * GAP_INTERVAL_CYCLES, "last_in": n_events * N_IN_WORDS - 1}
        self.probe.values.update({PROBE_REGISTERS[name]: value for name, value in values.items()})

    def maybe_run(self):
        if self.armed != {MM2S_LENGTH, S2MM_LENGTH, AP_CTRL}:
            return
        n_events = self.ip.values[N_EVENTS]
        first = (self.dma.values.get(MM2S_SA, 0) - IN_PHYS) // (N_IN_WORDS * WORD_BYTES)
        wanted = {MM2S_LENGTH: n_events * N_IN_WORDS * WORD_BYTES, S2MM_LENGTH: n_events * N_OUT_WORDS * WORD_BYTES,
                  MM2S_SA: IN_PHYS + first * N_IN_WORDS * WORD_BYTES,
                  S2MM_DA: OUT_PHYS + first * N_OUT_WORDS * WORD_BYTES}
        for offset, value in wanted.items():
            if self.dma.values.get(offset) != value:
                raise RuntimeError(f"DMA register {offset:#x} = {self.dma.values.get(offset)}, expected {value}")
        if first < 0 or first + n_events > len(self.in_buf):
            raise RuntimeError(f"events {first} to {first + n_events} fall outside the buffers")
        np.asarray(self.in_buf[first:first + n_events]).tofile(self.work / "in.bin")
        result = subprocess.run([*self.command, "run", str(self.work / "in.bin"), str(n_events),
                                 str(self.ip.values[THRESHOLD]), str(self.work / "out.bin")],
                                cwd=self.cwd, capture_output=True, text=True, check=True)
        outputs = np.fromfile(self.work / "out.bin", dtype=np.uint64).reshape(n_events, N_OUT_WORDS)
        self.out_buf[first:first + n_events] = outputs
        self.ip.values[N_TRIGGERED] = int(result.stdout.split(",")[3])
        self.ip.values[AP_CTRL] = AP_DONE | AP_IDLE
        self.dma.values.update({MM2S_DMASR: DMA_IDLE, S2MM_DMASR: DMA_IDLE})
        self.probe_batch(n_events)
        self.armed.clear()
        self.batches += 1
        self.batch_sizes.append(n_events)


def open_mock(command, work, largest, cwd=None, fclk0_mhz=FCLK0_MHZ):
    """Hardware dict and overlay info shaped like open_board in run_board.py; command runs the C++ model."""
    mock = MockTrigger(command, work, largest, cwd)
    hardware = {"dma": mock.dma, "ip": mock.ip, "probe": mock.probe, "in_buf": mock.in_buf, "out_buf": mock.out_buf,
                "mock": mock}
    return hardware, {"fclk0_mhz": fclk0_mhz, "mock": True}
