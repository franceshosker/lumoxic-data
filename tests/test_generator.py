"""Tests for photon data generator."""

import tempfile
from pathlib import Path

from lumoxic_data.generator import PhotonDataGenerator
from lumoxic_data.config import DataConfig


def test_generate():
    gen = PhotonDataGenerator()
    samples = gen.generate(50, bounces=8)
    assert len(samples) == 50
    for s in samples:
        assert 380 <= s.wavelength <= 780
        assert len(s.bits) == 8
        assert s.label in (0, 1)


def test_generate_spectrum():
    gen = PhotonDataGenerator()
    samples = gen.generate_spectrum(10, wavelengths=[450, 550, 650])
    assert len(samples) == 30
    wls = {s.wavelength for s in samples}
    assert wls == {450, 550, 650}


def test_save_json():
    gen = PhotonDataGenerator()
    samples = gen.generate(10)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.json"
        gen.save(samples, path)
        assert path.exists()
        assert path.stat().st_size > 0


def test_save_csv():
    gen = PhotonDataGenerator()
    samples = gen.generate(10)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.csv"
        gen.save_csv(samples, path)
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 11  # header + 10 rows
