"""Dataset statistics — summary metrics for photon datasets."""

import math

import numpy as np

from lumoxic_data.generator import PhotonSample


class DatasetStats:
    @staticmethod
    def summary(samples: list[PhotonSample]) -> dict:
        n = len(samples)
        if n == 0:
            return {"count": 0}
        wls = [s.wavelength for s in samples]
        angles = [s.angle for s in samples]
        labels = [s.label for s in samples]
        all_bits = [b for s in samples for b in s.bits]
        return {
            "count": n,
            "wavelength_mean": float(np.mean(wls)),
            "wavelength_std": float(np.std(wls)),
            "wavelength_min": min(wls),
            "wavelength_max": max(wls),
            "angle_mean": float(np.mean(angles)),
            "angle_std": float(np.std(angles)),
            "label_distribution": {
                "0": labels.count(0),
                "1": labels.count(1),
            },
            "label_balance": labels.count(1) / n,
            "total_bits": len(all_bits),
            "bit_frequency_1": sum(all_bits) / max(len(all_bits), 1),
            "mean_entropy": float(np.mean([DatasetStats._sample_entropy(s) for s in samples])),
        }

    @staticmethod
    def _sample_entropy(s: PhotonSample) -> float:
        n = len(s.bits)
        if n == 0:
            return 0.0
        p1 = sum(s.bits) / n
        p0 = 1 - p1
        entropy = 0.0
        for p in [p0, p1]:
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy

    @staticmethod
    def wavelength_histogram(samples: list[PhotonSample], bins: int = 10) -> dict:
        wls = np.array([s.wavelength for s in samples])
        counts, edges = np.histogram(wls, bins=bins)
        return {
            "counts": counts.tolist(),
            "bin_edges": edges.tolist(),
        }

    @staticmethod
    def correlation_matrix(samples: list[PhotonSample]) -> np.ndarray:
        features = np.array([
            [s.wavelength, s.angle, sum(s.bits), s.label]
            for s in samples
        ], dtype=np.float64)
        return np.corrcoef(features.T)
