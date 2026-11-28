# fpga-anomaly-detection

A small reproduction of the Level-1 trigger anomaly detector from [Govorkova et al., Nature Machine Intelligence 4, 154 (2022)](https://arxiv.org/abs/2108.03986), scaled down to a PYNQ-Z1 board (Zynq-7020).

The idea of the paper is easy to state: train an autoencoder only on ordinary LHC collisions and keep the events it finds strange. At the L1 trigger that decision has to be made in hardware, in about a microsecond, while letting through roughly one background event in 100,000. I wanted to see how much of that I could rebuild with the public data, hls4ml and a much smaller FPGA.

So far the model is trained, quantized and synthesized. Running it on the board is the next step.

## The data

The authors published the dataset on Zenodo (CC-BY 4.0): 4 million Standard Model events with at least one lepton, and four new-physics signals (A → 4ℓ, LQ → bτ, h⁰ → ττ, h± → τν) that the model never sees during training. Each event is what the L1 trigger reconstructs: missing transverse energy, up to 4 electrons, 4 muons and 10 jets, each with pT, η and φ. That makes 57 inputs, with zeros where an object is missing.

## What I found

**Choosing the model by the tail.** I first tuned the VAE the usual way, by AUC. The reconstruction AUCs came out within two points of Table 1 of the paper, but at a false positive rate of 10⁻⁵, which is where a trigger actually works, the KL score kept only 0.2 % of the A → 4ℓ signal against 5.3 % in the paper. Scanning β and choosing it by the efficiency at FPR 10⁻⁵ on held-out background fixed that: with β = 1 the KL score keeps 7.8 %. The price is an AUC 5 to 9 points below the paper. With this β the latent space collapses and the encoder behaves like a one-class model that only reacts to large deviations. I could not find a β that gives both, as the paper does; they did not publish theirs, and I only had the public sample to train on.

![β scan](results/stage2/beta_scan.png)

**Quantization.** Quantization-aware training did not work here. With β = 1 the loss is only the KL term, and with few bits the network falls into the trivial solution of a constant output. Post-training quantization of the float encoder keeps the full tail from 12 bits up, so that is the version that goes to hardware. Below 12 bits the tail is lost quickly. The 12-bit encoder does lose AUC (65 to 78 %), because rounding scrambles the order of the ordinary events, which all have very similar scores; the rare events stay on top, and those are the ones the trigger keeps.

![Bit-width scan](results/stage2/bit_scan.png)

**Hardware.** hls4ml 1.3.1 with Vitis HLS 2022.2, for the xc7z020 at 100 MHz. My first version needed 221 % of the LUTs according to the HLS estimate. Sharing multipliers (reuse factor 19) and removing the dataflow FIFOs between layers brought the estimate under the size of the chip. That estimate was wrong in both directions. After place and route the whole design, with the DMA and the AXI interconnect, uses 42 % of the LUTs and 75 % of the DSPs, about half the LUTs HLS predicted, but it first missed 100 MHz by 1.4 ns. The slow paths were the wide multipliers of the BatchNorm and LeakyReLU layers, which carry 32 fractional bits so that the circuit stays bit-exact, and they had a single register stage. Giving them four stages, and the other multipliers two, closed timing with 0.35 ns to spare. The encoder now takes 179 clock cycles, 1.8 µs per event. The anomaly score and the comparison against a programmable threshold are also in the fabric, so the IP gives one trigger bit per event. That is much slower than the design in the paper, which ran on a far larger FPGA, but it fits.

![HLS design points](results/stage3/design_points.png)

The C++ model of the circuit matches an exact fixed-point reference in 299,997 of 300,000 test events, and its trigger efficiencies are the same as those of the quantized Keras model.

![Circuit vs QKeras](results/stage3/circuit_agreement.png)

| Signal efficiency at FPR 10⁻⁵ | LQ → bτ | A → 4ℓ | h± → τν | h⁰ → ττ |
|---|---|---|---|---|
| Paper, VAE D<sub>KL</sub> | 0.07 % | 5.27 % | 0.08 % | 0.11 % |
| This repo, float, β = 1 | 0.10 (0.09-0.11) % | 7.8 (7.6-8.0) % | 0.08 (0.07-0.10) % | 0.09 (0.08-0.11) % |
| This repo, 12-bit circuit | 0.14 (0.13-0.15) % | 7.8 (7.6-7.9) % | 0.12 (0.11-0.13) % | 0.16 (0.14-0.17) % |

The ranges are 68 % bootstrap intervals over the test sample. That sample has 1.6 million background events, so only 16 of them sit above the threshold at FPR 10⁻⁵, and bootstrapping such an extreme quantile tends to give intervals that are a bit too narrow; I read them as a lower bound on the uncertainty. As in the paper, the signals were also used to choose β.

![Trigger tail with bootstrap intervals](results/stage3/tail_uncertainty.png)

## Next

Build the block design with an AXI DMA, run the IP on the PYNQ-Z1 and measure latency and throughput on the board, against its own ARM core.

## Running it

You need Python 3.11. The HLS part needs Vitis HLS 2022.2 on Windows; `hls/run_hls.bat` expects it in `Z:\Xilinx`. hls4ml does not build its C++ emulation on Windows out of the box, so `ad/hls.py` compiles it with the MinGW that comes with Vitis.

```
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python download_data.py
```

Float models (5 to 15 minutes each on a CPU):

```
python train.py ae
python train.py vae
python evaluate.py
```

β by the trigger tail, then quantization:

```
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

Models go to `models/`, numbers and figures to `results/`, and the HLS projects to `build/`.

### Running on the board

The overlay is built with Vivado 2022.2, also from `Z:\Xilinx`, and goes to `overlay/`. Then I pack 16,384 test events, the outputs the hls4ml emulation gives for them, the overlay and the C++ sources into one archive:

```
board/run_vivado.bat
python prepare_board.py
```

The PYNQ-Z1 runs the PYNQ 3.0 image. I copy `build/board_payload.tar.gz` to it over the micro-USB console, unpack it and run:

```
tar xzf board_payload.tar.gz
sudo bash anomaly-z1/run_board.sh
```

It loads the overlay, compares every output word with the emulation, times batches of 1 to 65,536 events through the DMA and runs the same C++ model on the ARM core for comparison. The numbers end up in `anomaly-z1/results/`.
