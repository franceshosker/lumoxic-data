"""Preprocessor — normalizes and transforms photon data."""

import numpy as np

from lumoxic_data.generator import PhotonSample


class Preprocessor:
    @staticmethod
    def normalize_angles(samples: list[PhotonSample], low: float = 0.0, high: float = 90.0) -> list[PhotonSample]:
        out = []
        for s in samples:
            norm_bounces = [(a - low) / (high - low) for a in s.bounces]
            norm_angle = (s.angle - low) / (high - low)
            out.append(PhotonSample(
                wavelength=s.wavelength, angle=norm_angle,
                bounces=norm_bounces, bits=s.bits, label=s.label,
            ))
        return out

    @staticmethod
    def normalize_wavelength(samples: list[PhotonSample]) -> list[PhotonSample]:
        out = []
        for s in samples:
            norm_wl = (s.wavelength - 380) / (780 - 380)
            out.append(PhotonSample(
                wavelength=int(norm_wl * 1000),
                angle=s.angle, bounces=s.bounces,
                bits=s.bits, label=s.label,
            ))
        return out

    @staticmethod
    def pad_bits(samples: list[PhotonSample], length: int) -> list[PhotonSample]:
        out = []
        for s in samples:
            bits = s.bits[:length]
            bits = bits + [0] * (length - len(bits))
            out.append(PhotonSample(
                wavelength=s.wavelength, angle=s.angle,
                bounces=s.bounces, bits=bits, label=s.label,
            ))
        return out

    @staticmethod
    def filter_by_wavelength(samples: list[PhotonSample], wl_min: int, wl_max: int) -> list[PhotonSample]:
        return [s for s in samples if wl_min <= s.wavelength <= wl_max]

    @staticmethod
    def filter_by_entropy(samples: list[PhotonSample], min_entropy: float) -> list[PhotonSample]:
        import math
        out = []
        for s in samples:
            n = len(s.bits)
            if n == 0:
                continue
            ones = sum(s.bits)
            zeros = n - ones
            p1 = ones / n
            p0 = zeros / n
            entropy = 0.0
            for p in [p0, p1]:
                if p > 0:
                    entropy -= p * math.log2(p)
            if entropy >= min_entropy:
                out.append(s)
        return out

    @staticmethod
    def augment_flip(samples: list[PhotonSample]) -> list[PhotonSample]:
        aug = []
        for s in samples:
            flipped_bits = [1 - b for b in s.bits]
            flipped_label = 1 - s.label
            aug.append(PhotonSample(
                wavelength=s.wavelength, angle=s.angle,
                bounces=s.bounces, bits=flipped_bits, label=flipped_label,
            ))
        return samples + aug
