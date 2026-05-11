"""Tests for dataset loader."""

import tempfile
from pathlib import Path

from lumoxic_data.generator import PhotonDataGenerator
from lumoxic_data.loader import DatasetLoader


def test_load_json():
    gen = PhotonDataGenerator()
    samples = gen.generate(20)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.json"
        gen.save(samples, path)
        loaded = DatasetLoader.load_json(path)
        assert len(loaded) == 20
        assert loaded[0].wavelength == samples[0].wavelength


def test_load_csv():
    gen = PhotonDataGenerator()
    samples = gen.generate(20)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.csv"
        gen.save_csv(samples, path)
        loaded = DatasetLoader.load_csv(path)
        assert len(loaded) == 20


def test_to_arrays():
    gen = PhotonDataGenerator()
    samples = gen.generate(50, bounces=8)
    X, y = DatasetLoader.to_arrays(samples)
    assert X.shape == (50, 8)
    assert y.shape == (50,)


def test_catalog():
    gen = PhotonDataGenerator()
    samples = gen.generate(10)
    with tempfile.TemporaryDirectory() as tmp:
        gen.save(samples, Path(tmp) / "a.json")
        gen.save(samples, Path(tmp) / "b.json")
        cat = DatasetLoader.catalog(tmp)
        assert len(cat) == 2
