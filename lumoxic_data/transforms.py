"""Transforms — convert between data representations."""

import numpy as np

from lumoxic_data.generator import PhotonSample


class Transforms:
    @staticmethod
    def bits_to_bytes(bits: list[int]) -> bytes:
        padded = bits + [0] * ((8 - len(bits) % 8) % 8)
        result = bytearray()
        for i in range(0, len(padded), 8):
            byte = 0
            for j in range(8):
                byte = (byte << 1) | padded[i + j]
            result.append(byte)
        return bytes(result)

    @staticmethod
    def bits_to_hex(bits: list[int]) -> str:
        return Transforms.bits_to_bytes(bits).hex()

    @staticmethod
    def bits_to_int(bits: list[int]) -> int:
        val = 0
        for b in bits:
            val = (val << 1) | b
        return val

    @staticmethod
    def samples_to_matrix(samples: list[PhotonSample]) -> np.ndarray:
        return np.array([s.bits for s in samples], dtype=np.float32)

    @staticmethod
    def samples_to_feature_matrix(samples: list[PhotonSample]) -> np.ndarray:
        rows = []
        for s in samples:
            features = [
                s.wavelength / 780.0,
                s.angle / 90.0,
                sum(s.bits) / max(len(s.bits), 1),
                len(s.bits),
            ]
            rows.append(features)
        return np.array(rows, dtype=np.float32)

    @staticmethod
    def flatten_bounces(samples: list[PhotonSample], max_bounces: int = 16) -> np.ndarray:
        rows = []
        for s in samples:
            bounces = s.bounces[:max_bounces]
            bounces = bounces + [0.0] * (max_bounces - len(bounces))
            rows.append(bounces)
        return np.array(rows, dtype=np.float32)
