"""Dataset splitting utilities."""

import numpy as np

from lumoxic_data.generator import PhotonSample


class Splitter:
    @staticmethod
    def train_test(samples: list[PhotonSample], test_ratio: float = 0.2,
                   seed: int = 42) -> tuple[list[PhotonSample], list[PhotonSample]]:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(samples))
        split = int(len(samples) * (1 - test_ratio))
        train_idx = indices[:split]
        test_idx = indices[split:]
        train = [samples[i] for i in train_idx]
        test = [samples[i] for i in test_idx]
        return train, test

    @staticmethod
    def train_val_test(samples: list[PhotonSample], val_ratio: float = 0.1,
                       test_ratio: float = 0.1, seed: int = 42
                       ) -> tuple[list[PhotonSample], list[PhotonSample], list[PhotonSample]]:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(samples))
        n = len(samples)
        val_end = int(n * val_ratio)
        test_end = val_end + int(n * test_ratio)
        val = [samples[i] for i in indices[:val_end]]
        test = [samples[i] for i in indices[val_end:test_end]]
        train = [samples[i] for i in indices[test_end:]]
        return train, val, test

    @staticmethod
    def kfold(samples: list[PhotonSample], k: int = 5,
              seed: int = 42) -> list[tuple[list[PhotonSample], list[PhotonSample]]]:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(samples))
        folds = np.array_split(indices, k)
        result = []
        for i in range(k):
            test_idx = set(folds[i].tolist())
            train = [samples[j] for j in range(len(samples)) if j not in test_idx]
            test = [samples[j] for j in folds[i]]
            result.append((train, test))
        return result

    @staticmethod
    def stratified(samples: list[PhotonSample], test_ratio: float = 0.2,
                   seed: int = 42) -> tuple[list[PhotonSample], list[PhotonSample]]:
        rng = np.random.default_rng(seed)
        by_label: dict[int, list[PhotonSample]] = {}
        for s in samples:
            by_label.setdefault(s.label, []).append(s)
        train, test = [], []
        for label_samples in by_label.values():
            indices = rng.permutation(len(label_samples))
            split = int(len(label_samples) * (1 - test_ratio))
            train.extend(label_samples[i] for i in indices[:split])
            test.extend(label_samples[i] for i in indices[split:])
        return train, test
