"""Download the LHC anomaly detection challenge files from Zenodo into data/ and check their md5."""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

FILES = {
    "background_for_training.h5": (5046389, "cf412e265c2d9a9951759105ada8197b"),
    "Ato4l_lepFilter_13TeV.h5": (5046446, "baf47b8ade398ce51c109be507b0fec0"),
    "leptoquark_LOWMASS_lepFilter_13TeV.h5": (5055454, "cba83b1de37e40b582daa1e93e23d3e9"),
    "hToTauTau_13TeV_PU20.h5": (5061633, "66d888d07da7a51d7be86cdb614e79f1"),
    "hChToTauNu_13TeV_PU20.h5": (5061688, "217b8cc69001b134acbf77738bedd84b"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    return parser.parse_args()


def md5_of(path, chunk_size=1 << 20):
    """Hex md5 of a file, read in chunks."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        chunk = handle.read(chunk_size)
        while chunk:
            digest.update(chunk)
            chunk = handle.read(chunk_size)
    return digest.hexdigest()


def download(record, name, target):
    """Stream one Zenodo file to disk."""
    url = f"https://zenodo.org/records/{record}/files/{name}?download=1"
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as handle:
        shutil.copyfileobj(response, handle)
    partial.replace(target)


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (record, md5) in FILES.items():
        target = data_dir / name
        if target.exists() and md5_of(target) == md5:
            print(f"{name}: already here", flush=True)
            continue
        print(f"{name}: downloading from Zenodo record {record}", flush=True)
        download(record, name, target)
        if md5_of(target) != md5:
            raise RuntimeError(f"{name}: md5 mismatch, delete it and try again")
        print(f"{name}: ok", flush=True)


if __name__ == "__main__":
    main()
