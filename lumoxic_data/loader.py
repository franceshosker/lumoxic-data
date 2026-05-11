"""Dataset loader — reads photon datasets from disk."""

import json
from pathlib import Path

import numpy as np

from lumoxic_data.generator import PhotonSample


class DatasetLoader:
    @staticmethod
    def load_json(path: str | Path) -> list[PhotonSample]:
        data = json.loads(Path(path).read_text())
        return [
            PhotonSample(
                wavelength=d["wavelength"],
                angle=d["angle"],
                bounces=d["bounces"],
                bits=d["bits"],
                label=d["label"],
            )
            for d in data
        ]

    @staticmethod
    def load_csv(path: str | Path) -> list[PhotonSample]:
        lines = Path(path).read_text().strip().split("\n")[1:]
        samples = []
        for line in lines:
            parts = line.split(",")
            wl = int(parts[0])
            angle = float(parts[1])
            bits = [int(c) for c in parts[2]]
            label = int(parts[3])
            samples.append(PhotonSample(
                wavelength=wl, angle=angle,
                bounces=[], bits=bits, label=label,
            ))
        return samples

    @staticmethod
    def to_arrays(samples: list[PhotonSample]) -> tuple[np.ndarray, np.ndarray]:
        X = np.array([s.bits for s in samples], dtype=np.float32)
        y = np.array([s.label for s in samples], dtype=np.int32)
        return X, y

    @staticmethod
    def catalog(directory: str | Path) -> list[dict]:
        directory = Path(directory)
        entries = []
        for f in sorted(directory.glob("*.json")):
            data = json.loads(f.read_text())
            entries.append({
                "name": f.stem,
                "path": str(f),
                "samples": len(data),
                "format": "json",
            })
        for f in sorted(directory.glob("*.csv")):
            lines = f.read_text().strip().split("\n")
            entries.append({
                "name": f.stem,
                "path": str(f),
                "samples": len(lines) - 1,
                "format": "csv",
            })
        return entries
