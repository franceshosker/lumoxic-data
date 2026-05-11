"""Photon dataset generator."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from lumoxic_data.config import DataConfig


@dataclass
class PhotonSample:
    wavelength: int
    angle: float
    bounces: list[float]
    bits: list[int]
    label: int

    def to_dict(self) -> dict:
        return {
            "wavelength": self.wavelength,
            "angle": self.angle,
            "bounces": self.bounces,
            "bits": self.bits,
            "label": self.label,
        }


class PhotonDataGenerator:
    def __init__(self, config: DataConfig | None = None):
        self.config = config or DataConfig()
        self.rng = np.random.default_rng(self.config.seed)

    def generate(self, n: int, bounces: int | None = None) -> list[PhotonSample]:
        bounces = bounces or self.config.max_bounces
        samples = []
        for _ in range(n):
            wl = int(self.rng.integers(*self.config.wavelength_range))
            angle = float(self.rng.uniform(*self.config.angle_range))
            bounce_angles = [
                float(self.rng.uniform(*self.config.angle_range))
                for _ in range(bounces)
            ]
            bits = [1 if a >= self.config.threshold else 0 for a in bounce_angles]
            label = 1 if sum(bits) > len(bits) // 2 else 0
            samples.append(PhotonSample(
                wavelength=wl, angle=angle,
                bounces=bounce_angles, bits=bits, label=label,
            ))
        return samples

    def generate_spectrum(self, n_per_wavelength: int, wavelengths: list[int] | None = None) -> list[PhotonSample]:
        wls = wavelengths or [380, 450, 520, 590, 650, 750]
        samples = []
        for wl in wls:
            for _ in range(n_per_wavelength):
                angle = float(self.rng.uniform(*self.config.angle_range))
                bounce_angles = [
                    float(self.rng.uniform(*self.config.angle_range))
                    for _ in range(self.config.max_bounces)
                ]
                bits = [1 if a >= self.config.threshold else 0 for a in bounce_angles]
                label = 1 if sum(bits) > len(bits) // 2 else 0
                samples.append(PhotonSample(
                    wavelength=wl, angle=angle,
                    bounces=bounce_angles, bits=bits, label=label,
                ))
        return samples

    def save(self, samples: list[PhotonSample], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [s.to_dict() for s in samples]
        path.write_text(json.dumps(data, indent=2))

    def save_csv(self, samples: list[PhotonSample], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["wavelength,angle,bits,label"]
        for s in samples:
            bit_str = "".join(str(b) for b in s.bits)
            lines.append(f"{s.wavelength},{s.angle:.2f},{bit_str},{s.label}")
        path.write_text("\n".join(lines) + "\n")
