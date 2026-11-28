# fpga-anomaly-detection

Small-scale reproduction of Govorkova et al., Nat. Mach. Intell. 4, 154 (2022), arXiv:2108.03986.
Stage 1 trains the float dense AE and VAE on the LHC anomaly detection challenge background and evaluates them on the four signal benchmarks.

Data (CC-BY 4.0, Zenodo records 5046389, 5046446, 5055454, 5061633, 5061688) goes in `data/`:
`background_for_training.h5`, `Ato4l_lepFilter_13TeV.h5`, `leptoquark_LOWMASS_lepFilter_13TeV.h5`, `hToTauTau_13TeV_PU20.h5`, `hChToTauNu_13TeV_PU20.h5`.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
.venv/Scripts/python train.py --model ae
.venv/Scripts/python train.py --model vae --beta 0.01
.venv/Scripts/python evaluate.py
```

Models are written to `models/`, metrics, ROC curves and loss curves to `results/stage1/`.
