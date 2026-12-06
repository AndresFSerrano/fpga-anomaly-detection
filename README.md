# Anomaly detection trigger on a PYNQ-Z1

A small reproduction of the Level-1 trigger anomaly detector from [Govorkova et al., Nature Machine Intelligence 4, 154 (2022)](https://arxiv.org/abs/2108.03986), running on a PYNQ-Z1 board (Zynq-7020).

The detector is an autoencoder trained only on ordinary LHC collisions. It keeps the events it finds strange, and at the L1 trigger that decision has to be taken in hardware, in well under a microsecond, letting through about one background event in 100,000. I trained it on the public dataset, turned it into a circuit with hls4ml, measured it on the board, distilled it into a network small enough to run seven times faster, and fed that network one whole event per clock to check that it keeps up with the LHC.

## Results

Measured on the board, inside the FPGA at 100 MHz:

| | Latency per event | New event every | Events per second | LUT / DSP |
|---|---|---|---|---|
| VAE encoder, 12 bits | 1.97 µs | 1.76 µs | 568,000 | 43 % / 75 % |
| Distilled student, 945 parameters | 0.28 µs | 0.15 µs | 6.7 million | 31 % / 26 % |
| Same student, events held in on-chip memory | 0.22 µs | 10 ns | 100 million | 33 % / 26 % |
| Same VAE in C++ on the board's ARM core | 1.1 ms | 1.1 ms | 910 | |

Both circuits return exactly the outputs of their C++ emulation on all 16,384 test events. Latency runs from the first input word to the word that carries the result, counted by a probe I placed on the IP's streams. With the events in on-chip memory it runs from the last input word to the first result.

![Time per event on the board](results/stage5/board_timing.png)

Signal efficiency at a false positive rate of 10⁻⁵:

| | LQ → bτ | A → 4ℓ | h± → τν | h⁰ → ττ |
|---|---|---|---|---|
| Paper, VAE D<sub>KL</sub> | 0.07 % | 5.27 % | 0.08 % | 0.11 % |
| VAE, float | 0.10 % | 7.8 % | 0.08 % | 0.09 % |
| VAE, 12-bit circuit | 0.14 % | 7.8 % | 0.12 % | 0.16 % |
| Student circuit | 0.14 % | 7.6 % | 0.14 % | 0.15 % |

The 68 % bootstrap intervals are in `results/stage3/tail_uncertainty.csv` and `results/stage5/tail_uncertainty.csv`.

## How it went

**Choosing the model by the tail.** Tuned by AUC, the VAE matched the paper within two points but kept only 0.2 % of A → 4ℓ at 10⁻⁵. Choosing β by the efficiency at 10⁻⁵ on held-out background fixed the tail, at the price of an AUC 5 to 9 points below the paper.

![β scan](results/stage2/beta_scan.png)

**Quantization.** Quantization-aware training fell into a constant output. Post-training quantization keeps the tail from 12 bits up, so the encoder goes to hardware with 12 bits.

**The circuit.** My first hls4ml version needed 221 % of the LUTs. Sharing multipliers (reuse factor 19) made it fit, and timing at 100 MHz closed after giving the wide BatchNorm multipliers four pipeline stages.

**On the board.** An AXI DMA feeds the IP from memory, and the probe counts clock cycles inside the fabric. The encoder works, but it is slow because it reuses its multipliers.

**Faster.** Following the knowledge distillation used in CMS's CICADA trigger, I trained a small network to predict the VAE's score. With 945 parameters it runs fully parallel: the network takes 10 clock cycles, and the circuit accepts a new event every 15, limited by reading 15 input words per event. It keeps the VAE's tail.

![Students against the teacher](results/stage5/tail_vs_latency.png)

**At the LHC rate.** The 15 words per event come from the board's 64-bit DMA, and its memory could not feed 40 million events per second anyway. So I load up to 2,048 events into on-chip memory and give the network one whole event per clock. On the board each extra event adds exactly one cycle: a new event every 10 ns, against one collision every 25 ns at the LHC. A single event takes 22 cycles, of which 10 are the network and the rest are reading, unpacking and storing.

![On-chip feed](results/stage6/bram_feed.png)

## Limits

- The signals were also used to choose β and the student, as in the paper, which is somewhat optimistic.
- The threshold at 10⁻⁵ rests on 16 background events.
- The student depends a lot on the training seed. I train three and keep the one that best follows the teacher on the top 0.1 % of background.
- On the board the events come from memory through the DMA, or from on-chip memory loaded by it. In the real trigger they arrive in parallel from the detector links.
- 0.22 µs for one event is still far from the tens of nanoseconds of the deployed triggers, which use smaller models, faster clocks and larger FPGAs.

## Running it

Python 3.11. The HLS and Vivado steps need Vitis HLS and Vivado 2022.2 on Windows, in `Z:\Xilinx`.

```
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python download_data.py
```

Float models, β and quantization:

```
python train.py ae
python train.py vae
python evaluate.py
python scan_beta.py
python quantize.py
```

HLS:

```
python convert_hls.py
hls/run_hls.bat
python plot_stage3.py
python bootstrap_tail.py
```

Student:

```
python distill.py
python convert_student.py
board/run_vivado.bat student
python plot_stage5.py
```

Student fed from on-chip memory:

```
python convert_bram.py
board/run_vivado.bat student_bram
python convert_bram.py --reuse-hls
```

Board overlays and payloads:

```
board/run_vivado.bat
python prepare_board.py
python prepare_board.py student
python prepare_board.py student_bram
```

The PYNQ-Z1 runs the PYNQ 3.0 image. I copy the archive over the micro-USB console and run:

```
tar xzf board_payload.tar.gz
sudo bash anomaly-z1/run_board.sh
```

The student and the on-chip test are the same with `board_payload_student.tar.gz` and `board_payload_student_bram.tar.gz`. With the `timing.csv` files copied back, `python plot_board.py` draws the board figures.
