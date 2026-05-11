"""Format converters — JSON, CSV, binary, numpy."""

import json
from pathlib import Path

import numpy as np

from lumoxic_data.generator import PhotonSample


class FormatConverter:
    @staticmethod
    def to_jsonl(samples: list[PhotonSample], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(s.to_dict()) for s in samples]
        path.write_text("\n".join(lines) + "\n")

    @staticmethod
    def from_jsonl(path: str | Path) -> list[PhotonSample]:
        lines = Path(path).read_text().strip().split("\n")
        return [
            PhotonSample(**json.loads(line))
            for line in lines if line.strip()
        ]

    @staticmethod
    def to_npz(samples: list[PhotonSample], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bits = np.array([s.bits for s in samples], dtype=np.int8)
        labels = np.array([s.label for s in samples], dtype=np.int8)
        wavelengths = np.array([s.wavelength for s in samples], dtype=np.int16)
        angles = np.array([s.angle for s in samples], dtype=np.float32)
        np.savez_compressed(path, bits=bits, labels=labels,
                            wavelengths=wavelengths, angles=angles)

    @staticmethod
    def from_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        data = np.load(path)
        return data["bits"], data["labels"], data["wavelengths"], data["angles"]

    @staticmethod
    def to_binary(samples: list[PhotonSample], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        all_bits = []
        for s in samples:
            all_bits.extend(s.bits)
        padded = all_bits + [0] * ((8 - len(all_bits) % 8) % 8)
        result = bytearray()
        for i in range(0, len(padded), 8):
            byte = 0
            for j in range(8):
                byte = (byte << 1) | padded[i + j]
            result.append(byte)
        path.write_bytes(bytes(result))
